//! **The constraints' definition** (`docs/pcs-interface.md` §2): every
//! constraint of a batch evaluated on the cells, what "the constraint holds"
//! means for every opening, which is tested against it, and the prover's
//! debug check. No commitment and no proof.

use crate::F128;
use morps_field::ZipEq;

use super::{Constraint, Grid};

impl Constraint {
    /// This constraint's left-hand side on `cells`, a box of `grid`'s
    /// ([`Constraint::fits`] holds): `Σ_u w_u·bit_u(cell)` over the rank-1
    /// term's cells and the bit-weighted named cells (`bit_u` the
    /// packing-basis coordinate, the word's bit `u`), plus `g·cell` over the
    /// cells read whole and `coeff·eq_k·cell` over each field tensor's block.
    fn eval_on(&self, grid: &Grid, cells: &[F128]) -> F128 {
        // `Σ_{u: bit_u(cell)} w_u`: a cell's bits against a slot vector.
        let bits_at = |idx: usize, w: &[F128]| w.iter().enumerate().filter(|&(u, _)| grid.packed_bit(cells, idx, u)).fold(F128::ZERO, |a, (_, &wu)| a + wu);
        let mut got = F128::ZERO;
        if let Some(r1) = &self.rank1 {
            let (rows, cols) = grid.rank1_tables(&r1.point);
            for (x, &ex) in rows.iter().enumerate() {
                for (c, &ec) in cols.iter().enumerate() {
                    got += ex * ec * bits_at((x << grid.log_wit_cols) + c, &r1.weights);
                }
            }
        }
        for (idx, shape, g) in &self.cells {
            got += if shape.is_field() { *g * cells[*idx] } else { bits_at(*idx, &shape.weights(*g)) };
        }
        for t in &self.tensors {
            for (k, e) in morps_field::eq_table(&t.point).into_iter().enumerate() {
                got += t.coeff * e * cells[t.first + k];
            }
        }
        got
    }
}

/// Every constraint of the batch evaluated on `cells`, in batching order.
/// The claimed values are not consulted.
///
/// # Errors
///
/// `cells` that do not fill the box, or a constraint that does not fit it
/// ([`Constraint::fits`]).
pub fn evaluate(grid: &Grid, cells: &[F128], batch: &[Constraint]) -> Result<Vec<F128>, String> {
    if cells.len() != grid.packed_len() {
        return Err(format!("{} cells for a {}-cell grid", cells.len(), grid.packed_len()));
    }
    for c in batch {
        c.fits(grid)?;
    }
    Ok(batch.iter().map(|c| c.eval_on(grid, cells)).collect())
}

/// Every constraint of the batch holds on `cells`.
///
/// # Errors
///
/// As [`evaluate`], and the first constraint whose value is not its claim.
pub fn check(grid: &Grid, cells: &[F128], batch: &[Constraint]) -> Result<(), String> {
    let got = evaluate(grid, cells, batch)?;
    match got.iter().zip_eq(batch).position(|(g, c)| *g != c.value) {
        Some(i) => Err(format!("constraint {i} does not hold on the grid")),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cs::{CellShape, LinearClaim};
    use crate::testing::SplitMix;
    use morps_field::eq_table;

    /// [`check`]'s refusal of the batch's first constraint.
    const HOLDS_NOT: &str = "constraint 0 does not hold on the grid";

    /// The evaluator is a point-evaluation claim's definition (the MLE of the
    /// bits at the point), and a wrong value or a wrong cell is rejected.
    #[test]
    fn the_evaluator_is_the_claims_definition() {
        let mut r = SplitMix(0x7211);
        let grid = Grid::new(3, 2);
        let cells: Vec<F128> = (0..grid.packed_len()).map(|_| r.f128()).collect();
        let point: Vec<F128> = (0..grid.log_wit_cols + grid.log_row_cube()).map(|_| r.f128()).collect();
        let intra: Vec<F128> = (0..morps_field::LOG_PACKING).map(|_| r.f128()).collect();
        let mut claim = LinearClaim { point, weights: eq_table(&intra), value: F128::ZERO };
        let batch = |c: &LinearClaim| vec![Constraint::linear(c, &grid).unwrap()];
        claim.value = evaluate(&grid, &cells, &batch(&claim)).unwrap()[0];
        // The MLE of the 2^7-bit rows over the zero-extended row cube, by hand.
        let bits: Vec<F128> = (0..4 * 4 * 128)
            .map(|b| {
                let (y, u) = (b / 128, b % 128);
                let z = if y < cells.len() { cells[y].to_u128() } else { 0 };
                F128::from_u128((z >> u) & 1)
            })
            .collect();
        let mut full = intra.clone();
        full.extend_from_slice(&claim.point);
        let eq = morps_field::eq_table(&full);
        let mle = eq.iter().zip(&bits).map(|(&e, &b)| e * b).fold(F128::ZERO, |s, v| s + v);
        assert_eq!(claim.value, mle, "the evaluator is the claim's definition");
        check(&grid, &cells, &batch(&claim)).expect("holds");

        let mut bad = claim.clone();
        bad.value += F128::ONE;
        assert_eq!(check(&grid, &cells, &batch(&bad)), Err(HOLDS_NOT.into()), "wrong value");
        let mut other = cells.clone();
        other[5] += F128::ONE;
        assert_eq!(check(&grid, &other, &batch(&claim)), Err(HOLDS_NOT.into()), "the claim is false of other cells");
    }

    /// A [`CellShape::Field`] cell contributes `g·cell` times its coefficient
    /// beside a rank-1 part; a wrong value, a wrong coefficient and an
    /// out-of-range cell are rejected.
    #[test]
    fn a_field_cell_reads_the_whole_element() {
        let mut r = SplitMix(0x51E1D);
        let grid = Grid::new(3, 2);
        let cells: Vec<F128> = (0..grid.packed_len()).map(|_| r.f128()).collect();
        let (y, g, y2, g2) = (5usize, r.f128(), 9usize, r.f128());
        let sparse = |shape: CellShape| Constraint { rank1: None, cells: vec![(y, shape.clone(), g), (y2, shape, g2)], value: F128::ZERO, tensors: Vec::new() };
        let field = sparse(CellShape::Field);
        let got = evaluate(&grid, &cells, std::slice::from_ref(&field)).unwrap();
        assert_eq!(got[0], g * cells[y] + g2 * cells[y2], "the cell whole, times its coefficient");

        // Beside a rank-1 part the two parts add.
        let point: Vec<F128> = (0..grid.log_wit_cols + grid.log_row_cube()).map(|_| r.f128()).collect();
        let intra: Vec<F128> = (0..morps_field::LOG_PACKING).map(|_| r.f128()).collect();
        let claim = LinearClaim { point, weights: eq_table(&intra), value: F128::ZERO };
        let lin = Constraint::linear(&claim, &grid).unwrap();
        let mut mixed = lin.clone();
        mixed.cells = field.cells.clone();
        let v = evaluate(&grid, &cells, &[lin, mixed.clone()]).unwrap();
        assert_eq!(v[1], v[0] + got[0], "rank-1 plus field");
        mixed.value = v[1];
        check(&grid, &cells, std::slice::from_ref(&mixed)).expect("holds");

        let mut bad = mixed.clone();
        bad.value += F128::ONE;
        assert_eq!(check(&grid, &cells, &[bad]), Err(HOLDS_NOT.into()), "wrong value");
        let mut bad = mixed.clone();
        bad.cells[0].2 += F128::ONE;
        assert_eq!(check(&grid, &cells, &[bad]), Err(HOLDS_NOT.into()), "wrong coefficient");
        let oob = Constraint { rank1: None, cells: vec![(grid.packed_len(), CellShape::Field, g)], value: F128::ZERO, tensors: Vec::new() };
        assert_eq!(
            evaluate(&grid, &cells, &[oob]),
            Err("constraint cell 12 outside the 12-cell grid".into()),
            "a field cell outside the grid is a shape error"
        );
    }
}
