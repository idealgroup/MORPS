//! Matrix-context leaves, computed from a file rather than from code.
//!
//! `docs/matrix-folding.md` §8.2 asks for one generic evaluation,
//! `M~(x, y) = eq(x)^T M eq(y)`, one call on the file's own expression: the
//! decider's whole structural dependence on a matrix is
//! [`morps_cart::Matrix::mle_at`], with no per-matrix code
//! (`docs/cart-format.md` §5, each kind's cheapest evaluation).
//!
//! **Bit order.** Variable `k` of a point carries bit `k` of the index
//! (`morps_field::eq_table`) on both axes of every matrix, whichever
//! protocol recorded the call, so the decider has no bit-order parameter
//! (`docs/design.md` §3).

use morps_cart::Matrix;
use morps_cart::affine::{AffineMap, read_contraction_param};
#[cfg(any(test, feature = "testing"))]
use morps_cart::store::MatrixStore;
use morps_core::F128;
use morps_core::claim::Placement;
use morps_field::eq_table;

use crate::error::{Error, Result};

/// **Check a declared placement against the file and the point's cubes**
/// before evaluating ([`Placement::mle`]): the file's matrix is at
/// `file_dims`, the call or claim at `dims`, and `placement` must
/// account for every difference — its own cubes when they agree, or a
/// lift of exactly this file into `dims` at an aligned column block that
/// fits. Anything else is refused: a size mismatch is never read as a
/// lift the level did not declare, which is how a block at another
/// offset or a wrong matrix would otherwise pass as the low corner of
/// whatever the file holds.
pub fn check_placement(placement: Placement, file_dims: (usize, usize), dims: (usize, usize)) -> Result<()> {
    let refuse = |what: String| Err(Error::Shape { what });
    match placement {
        Placement::Own if file_dims == dims => Ok(()),
        Placement::Own => {
            refuse(format!("the point is at {} x {} variables, the matrix at {} x {}, and no placement is declared", dims.0, dims.1, file_dims.0, file_dims.1))
        }
        Placement::Lifted { inner, .. } if inner != file_dims => {
            refuse(format!("the declared placement lifts a {} x {} matrix, the file's is {} x {}", inner.0, inner.1, file_dims.0, file_dims.1))
        }
        Placement::Lifted { inner, col_offset } => {
            let block = 1u128 << inner.1.min(127);
            if inner == dims || inner.0 > dims.0 || inner.1 > dims.1 || dims.1 >= 127 {
                return refuse(format!("a {} x {} matrix does not lift to {} x {}", inner.0, inner.1, dims.0, dims.1));
            }
            if !(col_offset as u128).is_multiple_of(block) || col_offset as u128 + block > 1u128 << dims.1 {
                return refuse(format!("a column block at {col_offset} is not an aligned block of the {}-variable cube", dims.1));
            }
            Ok(())
        }
    }
}

/// **A matrix's cubes**: its rows' and its columns' variables.
///
/// # Errors
///
/// [`Error::Shape`] for a side that is not a power of two: it has no MLE.
pub fn cubes_of(m: &Matrix<'_>) -> Result<(usize, usize)> {
    if !m.num_rows().is_power_of_two() || !m.num_cols().is_power_of_two() {
        return Err(Error::Shape { what: "both sides must be power-of-two sized to have an MLE".into() });
    }
    Ok((m.num_rows().trailing_zeros() as usize, m.num_cols().trailing_zeros() as usize))
}

/// §8.2's full evaluation: `M~(x, y) = eq(x)^T M eq(y)`, a scalar.
///
/// `x` binds the row variables and `y` the column variables, `x[k]` ↔ row
/// bit `k` and `y[k]` ↔ column bit `k`.
pub fn matrix_mle(matrix: &Matrix<'_>, x: &[F128], y: &[F128]) -> Result<F128> {
    let want = cubes_of(matrix)?;
    if (x.len(), y.len()) != want {
        return Err(Error::Shape { what: format!("point has {} row and {} column variables, matrix wants {} and {}", x.len(), y.len(), want.0, want.1) });
    }
    matrix.mle_at(x, y).map_err(|e| Error::Shape { what: e.to_string() })
}

/// **A vector's stored entries**, by row: a one-column matrix as its
/// nonzeros, sorted and summed, which is what a [`Contraction`] reads — a
/// few boxes of an index whose width is `2^25`, too wide to hold as a
/// dense table. A function of the matrix alone, so a decider
/// keeps one per content hash across runs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SparseColumn(Vec<(u64, F128)>);

impl SparseColumn {
    /// The column of `vector`, a one-column matrix.
    ///
    /// # Errors
    ///
    /// [`Error::Shape`] for a matrix of other than one column, or one that
    /// is replicated or generated — no vector a level declares is either.
    pub fn of(vector: &Matrix<'_>) -> Result<Self> {
        if vector.num_cols() != 1 || !vector.row_bits().repl.is_empty() {
            return Err(Error::Shape { what: "a sparse column is of an unreplicated one-column matrix".into() });
        }
        let mut out: Vec<(u64, F128)> = Vec::new();
        vector.walk_local(|r, _, d| out.push((r, d))).map_err(|e| Error::Shape { what: e.to_string() })?;
        // A `Sum`'s entries come per operand, unsorted; entries of one row add.
        out.sort_unstable_by_key(|e| e.0);
        out.dedup_by(|e, kept| {
            let same = e.0 == kept.0;
            if same {
                kept.1 += e.1;
            }
            same
        });
        out.shrink_to_fit();
        Ok(Self(out))
    }

    /// Entry `i`: zero where nothing is stored.
    pub fn at(&self, i: u64) -> F128 {
        self.0.binary_search_by_key(&i, |e| e.0).map_or(F128::ZERO, |k| self.0[k].1)
    }
}

/// **A vector contracted against a fixed-bytes weight**
/// ([`EvalShape::Contract`](morps_core::leaf::EvalShape::Contract), `keccak.fixed_contract`): the weight is
/// `Σ_p eq(ρ_low, ·)` over the cut map's pieces, each a box of the low
/// index bits, times `eq(ρ_high, ·)` over one box of the high bits; the
/// vector's index is `high ‖ low`, the high box's flat index shifted past
/// the pieces' `bits`.
///
/// The `param` is `[cut_lg, n_pieces]`, then each piece and then the high
/// box, each an [`AffineMap`] (`morps_cart::affine::read_contraction_param`); the inputs are
/// `ρ_low` (`cut_lg` coordinates) then `ρ_high` (the box's local bits).
/// A box is data: walking it needs no knowledge of what it is of.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Contraction {
    cut_lg: usize,
    pieces: Vec<AffineMap>,
    high: AffineMap,
}

impl Contraction {
    /// Read the weight's layout off a call's `param`.
    ///
    /// # Errors
    ///
    /// [`Error::Shape`] for a `param` that is not a cut width, a piece
    /// count, that many boxes and one more, for a box [`AffineMap::new`]
    /// refuses, for pieces that disagree on the cut axis, and for an index
    /// ([`Self::index_bits`]) of 64 bits or more, which no row reaches.
    pub fn decode(param: &[F128]) -> Result<Self> {
        let bad = |what: String| Error::Shape { what: format!("keccak.fixed_contract param: {what}") };
        let (cut_lg, pieces, high) = read_contraction_param(param).map_err(bad)?;
        let low_bits = pieces.first().ok_or_else(|| bad("no piece".into()))?.bits;
        if pieces.iter().any(|p| p.bits != low_bits || p.local_bits() != cut_lg) {
            return Err(bad("the pieces disagree on the cut axis".into()));
        }
        if high.bits + low_bits >= 64 {
            return Err(bad(format!("a {}-bit index past a u64 row", high.bits + low_bits)));
        }
        Ok(Self { cut_lg, pieces, high })
    }

    /// The vector's index width: the high box's bits above the pieces'.
    pub fn index_bits(&self) -> usize {
        self.high.bits + self.pieces[0].bits
    }

    /// The contraction of a column already read ([`SparseColumn::of`]) at
    /// `ρ_low ‖ ρ_high`.
    pub fn eval_column(&self, column: &SparseColumn, inputs: &[F128]) -> Result<F128> {
        if inputs.len() != self.cut_lg + self.high.local_bits() {
            return Err(Error::Shape {
                what: format!("keccak.fixed_contract: {} inputs for {} + {} coordinates", inputs.len(), self.cut_lg, self.high.local_bits()),
            });
        }
        let (low, high) = inputs.split_at(self.cut_lg);
        let (eq_low, eq_high) = (eq_table(low), eq_table(high));
        let shift = self.pieces[0].bits;
        let cells: Vec<(usize, usize)> = self.pieces.iter().flat_map(AffineMap::cells).collect();
        let high_cells: Vec<(usize, usize)> = self.high.cells().collect();
        if let Some(out) = Self::by_entries(column, (&eq_low, &cells, shift), (&eq_high, &high_cells, self.high.bits)) {
            return Ok(out);
        }
        let mut out = F128::ZERO;
        for (hl, hf) in high_cells {
            let mut inner = F128::ZERO;
            for &(ll, lf) in &cells {
                inner += eq_low[ll] * column.at(((hf << shift) | lf) as u64);
            }
            out += eq_high[hl] * inner;
        }
        Ok(out)
    }

    /// **The contraction as one pass over the stored entries**, when that
    /// is the shorter walk: the weight is a product of a low and a high
    /// factor, each a table over its side's flat index (`Σ eq` over the
    /// cells landing there), and an entry at `high ‖ low` contributes its
    /// value times both. `None` — the caller looks the cells up instead —
    /// when the boxes have fewer cells than the column has entries, or when
    /// a side's index is too wide for a table. A cell fits its side's bits
    /// ([`AffineMap::new`]).
    fn by_entries(
        column: &SparseColumn,
        (eq_low, cells, low_bits): (&[F128], &[(usize, usize)], usize),
        (eq_high, high_cells, high_bits): (&[F128], &[(usize, usize)], usize),
    ) -> Option<F128> {
        const WIDEST: usize = 20;
        if cells.len().saturating_mul(high_cells.len()) <= column.0.len() || low_bits > WIDEST || high_bits > WIDEST {
            return None;
        }
        let table = |eq: &[F128], cells: &[(usize, usize)], bits: usize| {
            let mut t = vec![F128::ZERO; 1 << bits];
            for &(l, f) in cells {
                t[f] += eq[l];
            }
            t
        };
        let (wl, wh) = (table(eq_low, cells, low_bits), table(eq_high, high_cells, high_bits));
        let mask = (1u64 << low_bits) - 1;
        let mut out = F128::ZERO;
        let mut entries = column.0.iter().peekable();
        while let Some(&(i, _)) = entries.peek() {
            // One high index's entries are consecutive: its weight once.
            let h = i >> low_bits;
            let mut inner = F128::ZERO;
            while let Some(&&(j, v)) = entries.peek().filter(|e| e.0 >> low_bits == h) {
                inner += wl[(j & mask) as usize] * v;
                entries.next();
            }
            out += *wh.get(h as usize)? * inner;
        }
        Some(out)
    }
}

/// An evaluation at a pair of points: the one form a matrix's extension
/// is handed to a placement in ([`mle`]).
#[cfg(any(test, feature = "testing"))]
type PointEval<'a> = dyn Fn(&[F128], &[F128]) -> Result<F128> + 'a;

/// **The cubes of a matrix `store` answers for.**
///
/// # Errors
///
/// As [`MatrixStore::with_matrix`], and a side that is not a power of two.
#[cfg(any(test, feature = "testing"))]
pub fn cubes(store: &MatrixStore, digest: &[u8; 32]) -> Result<(usize, usize)> {
    store.with_matrix(digest, crate::leaf::cubes_of)?
}

/// **`M~(x, y)` for any matrix `store` answers for, placed as declared**
/// ([`crate::matrix_mle`]), at its own cubes or lifted into the point's by
/// `placement` ([`Placement::mle`]). The placement is checked against the
/// file and the point first ([`crate::leaf::check_placement`]): a point at
/// other cubes than the declaration accounts for is refused.
///
/// # Errors
///
/// As [`MatrixStore::with_matrix`], [`crate::leaf::check_placement`]'s,
/// and the evaluations'. A test's, as the oracles that call it are
/// (`Decider::decide_claims`).
#[cfg(any(test, feature = "testing"))]
pub fn mle(store: &MatrixStore, digest: &[u8; 32], placement: Placement, x: &[F128], y: &[F128]) -> Result<F128> {
    crate::leaf::check_placement(placement, cubes(store, digest)?, (x.len(), y.len()))?;
    let at = |f: &PointEval<'_>| placement.mle(x, y, f);
    store.with_matrix(digest, |m| at(&|x, y| crate::matrix_mle(m, x, y)))?
}
