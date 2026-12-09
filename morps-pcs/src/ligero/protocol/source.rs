//! The constraint-source contract and its rank-one geometry: `ConstraintSource`, `RankOneGeometry`, `ResidualTable`.

use super::*;
use morps_field::ZipEq;

/// A source of linear constraints over the committed bits. Weights are
/// streamed per touched cell as slot vectors; untouched cells are zero.
/// Application constraints must be supported on the witness region only
/// (spec §1, mask-region isolation).
pub trait ConstraintSource<V: Arith = F128> {
    /// Number of constraints this source contributes.
    fn len(&self) -> usize;
    /// The claimed value `c_i`, in the value ring `V`: the verifier's claim
    /// check is domain arithmetic, so a caller whose values are derived (the
    /// join's row constants, `docs/recursion.md` §11) hands them over as
    /// domain values. Everything else here is `F128`.
    fn value(&self, i: usize) -> V;
    /// Stream constraint `i`'s bit weights: `sink(row, col, w_slots)`, `w`
    /// entries (`docs/packing-field.md` §3). Every cell must be a `P`-row
    /// cell, `row < Layout::p_rows()` (`docs/packing-field.md` §2): a bit weight on an
    /// `L`-row is a false claim. The residual table's window and
    /// `mu::constraint` assert it.
    fn for_each_weight(&self, i: usize, sink: &mut dyn FnMut(usize, usize, &[F128]));

    /// Stream constraint `i`'s field cells in the value ring: `sink(row, col,
    /// g)`, cells read as whole field elements
    /// (`morps_core::cs::CellShape::Field`, `docs/zk-lincheck.md` §3.1).
    ///
    /// They have no bit form: absent from [`Self::for_each_weight`], `t` and the
    /// A-transform, their residual weight is the coefficient, and
    /// `G(y) = Σ_i λ^i·g_i(y)` enters `W′` directly. So the batched value of a
    /// field row is not reconstructible from `t`, and the claim check is a
    /// derivation (§3.2). The verifier adds their `pow·g·eq(α, row)` in its
    /// domain ([`verify_row_half`]), hence `V`.
    ///
    /// Default: none. Cells may repeat; consumers accumulate.
    fn for_each_field_cell(&self, _i: usize, _sink: &mut dyn FnMut(usize, usize, V)) {}

    /// Stream constraint `i`'s row cells in the value ring: `sink(row, col, g)`,
    /// field cells whose coefficient is an entry of one of `P̂`'s rows
    /// (`morps_core::cs::CellShape::Row`, `docs/recursion.md` §2.5).
    /// The prover reads them as field cells ([`Self::for_each_field_weight_scaled`]);
    /// the verifier takes the batch's whole contraction as one output of
    /// `pcs.p_hat` ([`PHat`]). Default: none.
    fn for_each_row_cell(&self, _i: usize, _sink: &mut dyn FnMut(usize, usize, V)) {}

    /// Stream constraint `i`'s field tensors in the value ring:
    /// `sink(row, col₀, point, g)` for an aligned run of `2^k` field cells of
    /// one row from committed column `col₀`, read as
    /// `g·Σ_c eq(point, c)·cell(row, col₀ + c)` (`morps_core::cs::FieldTensor`,
    /// `docs/recursion.md` §3.6). The prover reads each cell at
    /// its eq weight ([`Self::for_each_field_weight_scaled`]); the verifier adds the
    /// block's share of `μ̃(ξ)` as one product (`mu`'s S7). Default: none.
    #[allow(clippy::type_complexity, reason = "a callback sink's signature; an alias would only rename it")]
    fn for_each_field_tensor(&self, _i: usize, _sink: &mut dyn FnMut(usize, usize, &[V], V)) {}

    /// Stream constraint `i`'s orbit cells: `sink(row, col, j)` for a cell whose
    /// orbit weight is `A_i = [i = j]` (it adds straight into `t_j`) and whose
    /// residual weight is `eq(r'', j)` (`docs/packing-field.md` §3.1). That
    /// weight is known only after `t` is sent, so it is neither a bit weight nor
    /// a statement-bound field coefficient, and the residual paths that hold
    /// `eq(r'')` consume it.
    ///
    /// Such a constraint must enter the batch at coefficient 1 (§3.1):
    /// [`batch_coefficients`] decides it and the paths assert it. Default:
    /// none; R1′'s pad block is the only user.
    fn for_each_orbit_cell(&self, _i: usize, _sink: &mut dyn FnMut(usize, usize, usize)) {}

    /// [`Self::for_each_field_cell`] and [`Self::for_each_row_cell`] as field
    /// elements, plus the field tensors expanded at their eq weights, the
    /// prover's reading, at batching coefficient `pow`: each
    /// weight `pow·g`, a tensor's table seeded at `pow·g`
    /// ([`morps_field::eq_table_scaled`]) so its entries cost the
    /// table's one product each.
    fn for_each_field_weight_scaled(&self, i: usize, pow: F128, sink: &mut dyn FnMut(usize, usize, F128)) {
        let mut public = |r: usize, c: usize, g: V| sink(r, c, pow * g.public().expect("field coefficients are field elements on this path"));
        self.for_each_field_cell(i, &mut public);
        self.for_each_row_cell(i, &mut public);
        self.for_each_field_tensor(i, &mut |r, c, point, g| {
            let point: Vec<F128> = point.iter().map(|x| x.public().expect("a tensor's point is field elements on this path")).collect();
            let g = g.public().expect("field coefficients are field elements on this path");
            for (k, e) in morps_field::eq_table_scaled(&point, pow * g).into_iter().enumerate() {
                sink(r, c + k, e);
            }
        });
    }

    /// Accumulate constraint `i`'s contribution to the orbit values
    /// `t_i = Σ_cells f·A_i(cell)`, `A_i = Σ_u β_u^∨·W(cell,u)^{2^i}`
    /// (`docs/packing-field.md` §3), at batching coefficient `pow`
    /// ([`batch_coefficients`]). The power is folded into the weights before the
    /// A-transform, which is only F₂-linear. The default walks the dense
    /// weights, one [`twist::kappa_of`] each; structured sources override.
    fn accumulate_orbit(&self, i: usize, pow: F128, get_f: &mut dyn FnMut(usize, usize) -> F128, t: &mut [F128]) {
        self.for_each_weight(i, &mut |r, c, w| {
            let mut w = w.to_vec();
            for wu in w.iter_mut() {
                *wu *= pow;
            }
            let a = twist::kappa_of(&w);
            let f = get_f(r, c);
            for (tk, ak) in t.iter_mut().zip_eq(a.iter()) {
                *tk += f * *ak;
            }
        });
    }

    /// Stream constraint `i`'s bit-weighted residual weights
    /// `W′_bits(row, col) = Σ_i eq(r'',i)·A_i(row, col)` as
    /// `sink(row, col, w′)`.
    ///
    /// Contract: exactly `for_each_weight`'s cells, with
    /// `w′ = residual_weight_fast(eq_map, pow·w_slots)`, `eq_map =
    /// fast::lambda_map(eq_table(r''))` (pow folded in before the projection).
    /// Field cells are not this stream's; [`Self::for_each_residual_weight`]
    /// adds them. Cells may repeat; consumers accumulate.
    ///
    /// A rank-1 source (`a·w` for fixed `w`, varying `a`) streams
    /// `W′(cell) = Σ_g bit_g(pow·a)·G_g` with `G_g = Σ_u Λ′(w_u·x^g)·β_u^∨`, one
    /// `F2Map` application per cell.
    fn for_each_bit_residual_weight(&self, i: usize, pow: F128, eq_map: &F2Map, sink: &mut dyn FnMut(usize, usize, F128)) {
        self.for_each_weight(i, &mut |r, c, w| {
            let mut w = w.to_vec();
            for wu in w.iter_mut() {
                *wu *= pow;
            }
            sink(r, c, residual_weight_fast(eq_map, &w));
        });
    }

    /// All three parts of `W′`: [`Self::for_each_bit_residual_weight`]'s cells,
    /// then [`Self::for_each_field_weight_scaled`]'s (`w′ = pow·g`), then
    /// [`Self::for_each_orbit_cell`]'s with `w′ = eq(r'', j)`. The prover's
    /// reading: its table carries `G`, since the row sumcheck starts from
    /// `s₀ + V_field` (`docs/zk-lincheck.md` §3.2). `eq` is the
    /// `w`-entry `eq(r'')` table and `eq_map` its `Λ′`.
    fn for_each_residual_weight(&self, i: usize, pow: F128, eq: &[F128], eq_map: &F2Map, sink: &mut dyn FnMut(usize, usize, F128)) {
        self.for_each_bit_residual_weight(i, pow, eq_map, sink);
        self.for_each_field_weight_scaled(i, pow, sink);
        self.for_each_orbit_cell(i, &mut |r, c, j| {
            debug_assert_eq!(pow, F128::ONE, "a constraint with orbit cells enters the batch at coefficient 1");
            sink(r, c, eq[j]);
        });
    }

    /// Accumulate constraint `i`'s residual weights into the column-major
    /// [`ResidualTable`] the row sumcheck folds: the same values as
    /// [`Self::for_each_residual_weight`], written rather than streamed. The
    /// default scatters, which suits the mask constraints and dense sources; a
    /// structured source fills whole columns ([`ResidualTable::columns_mut`])
    /// in order, in parallel. An override must accumulate an identical table
    /// (it may reassociate: addition is XOR).
    fn add_residual_weights(&self, i: usize, pow: F128, eq: &[F128], eq_map: &F2Map, tab: &mut ResidualTable<'_>) {
        self.for_each_residual_weight(i, pow, eq, eq_map, &mut |r, c, w| tab.add(r, c, w));
    }

    /// The values constraint `i` carries, in canonical order: the rank-1 term's
    /// point and its `w` slot weights (when it has one), then one coefficient
    /// per sparse cell. These vary across proofs of one shape and enter `μ̃(ξ)`
    /// as domain values (`docs/recursion.md` §11); the source keeps the
    /// shape. Default: none (the mask constraints are fixed patterns).
    fn values(&self, _i: usize) -> Vec<V> {
        Vec::new()
    }

    /// Declare constraint `i`'s rank-1 tensor: cell weights
    /// `eq(row_point, x)·eq(col_point, c)·w_slots` over the first `n_rows`
    /// committed rows and the `n_cols` committed columns, LSB bit order. The
    /// shape is returned; the point `[cols ‖ rows]` and the slot weights lead
    /// [`Self::values`]. It describes the tensor part only:
    /// [`Self::for_each_bit_cell`] reports the bit-weighted rest, field cells
    /// stream apart, and `μ̃(ξ)` adds them as species
    /// (`docs/zk-lincheck.md` §7.3, S1 to S3). Default `None`.
    fn rank_one(&self, _i: usize) -> Option<RankOneGeometry> {
        None
    }

    /// Stream constraint `i`'s bit-weighted sparse cells' shapes:
    /// `sink(row, col, w, k)` with `w` the cell's fixed slot vector (coefficient
    /// not applied) and `k` the coefficient's index in [`Self::values`], `None`
    /// for the constant one. `κ_i[w]` is a constant of the shape and the
    /// coefficient folds into the batching power (`docs/zk-lincheck.md` §7.3,
    /// S3: `Ψ` is F₂-linear in `w`, so it cannot be pulled through `κ`).
    /// Field cells are not this stream's.
    ///
    /// The default is [`Self::for_each_weight`] at unit coefficient, minus a
    /// declared rank-1 tensor (which S1 covers).
    #[allow(clippy::type_complexity, reason = "a callback sink's signature; an alias would only rename it")]
    fn for_each_bit_cell(&self, i: usize, sink: &mut dyn FnMut(usize, usize, &[F128], Option<usize>)) {
        if self.rank_one(i).is_some() {
            return;
        }
        self.for_each_weight(i, &mut |r, c, w| sink(r, c, w, None));
    }
}

/// A rank-1 tensor row's shape without its values
/// ([`ConstraintSource::rank_one`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RankOneGeometry {
    /// Coordinates of the row point (`≤ ν`, or the logical row cube's under a
    /// row map, which may be more).
    pub n_row_vars: usize,
    /// Coordinates of its column point.
    pub n_col_vars: usize,
    /// Committed rows the block covers.
    pub n_rows: usize,
    /// Committed columns it covers.
    pub n_cols: usize,
}

/// The residual-weight table under construction: the dense `cube_cols ×
/// n_rows` buffer the row sumcheck folds, in column-major blocks (column `c`
/// owns `[c·n_rows, (c+1)·n_rows)`), so columns fill in parallel. Ghost rows
/// `[n_rows, 2^ν)` are not stored and read as zero.
///
/// It enforces mask-region isolation (D3) as a window: an application
/// constraint may write only `row < support_rows`, `col < wit_cols`; a mask
/// constraint anywhere. [`for_each_constraint`] says which;
/// [`ResidualTable::add`] and [`ResidualTable::columns_mut`] are the only
/// ways in.
pub struct ResidualTable<'a> {
    tab: &'a mut [F128],
    cube: usize,
    max_rows: usize,
    max_cols: usize,
    /// Rows a bit-weighted species may write: the `P`-rows. Field and orbit
    /// cells take `max_rows`.
    max_bit_rows: usize,
}

impl<'a> ResidualTable<'a> {
    /// A view over `tab`, read as `cube`-long column blocks, with the
    /// window shut: [`ResidualTable::window`] opens it per constraint.
    pub(crate) fn new(tab: &'a mut [F128], cube: usize) -> Self {
        Self { tab, cube, max_rows: 0, max_cols: 0, max_bit_rows: 0 }
    }

    /// The column block's height, the committed rows `n_rows`.
    #[inline]
    pub fn cube(&self) -> usize {
        self.cube
    }

    /// Scatter one cell's weight, checked against the region window. A
    /// bit-weighted weight goes through [`ResidualTable::add_bit`].
    #[inline]
    pub fn add(&mut self, row: usize, col: usize, w: F128) {
        assert!(
            row < self.max_rows && col < self.max_cols,
            "constraint touches cell ({row},{col}), outside its region \
             (mask-region isolation, D3)"
        );
        self.tab[col * self.cube + row] += w;
    }

    /// Scatter one bit-weighted cell's weight: the region window plus isolation
    /// by alphabet (`docs/packing-field.md` §2): the bit witness is the
    /// `P`-rows.
    #[inline]
    pub fn add_bit(&mut self, row: usize, col: usize, w: F128) {
        assert!(
            row < self.max_bit_rows,
            "bit-weighted species touches L-row {row} of cell ({row},{col}) \
             (isolation by alphabet)"
        );
        self.add(row, col, w);
    }

    /// The first `n` columns' storage as one slice, for a source that fills
    /// columns (`par_chunks_mut(cube())` splits it). Entries past `max_rows`
    /// belong to ghost or random rows and must be left alone.
    pub fn columns_mut(&mut self, n: usize) -> &mut [F128] {
        assert!(n <= self.max_cols, "{n} columns, outside the region's {}", self.max_cols);
        &mut self.tab[..n * self.cube]
    }

    /// The window the current constraint may write in: the region, and inside
    /// it the rows its bit-weighted species may reach.
    pub(crate) fn window(&mut self, max_rows: usize, max_cols: usize, max_bit_rows: usize) {
        self.max_rows = max_rows;
        self.max_cols = max_cols;
        self.max_bit_rows = max_bit_rows;
    }
}
