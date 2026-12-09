//! Keccak's linear round map `m = π ∘ ρ ∘ θ` as a matrix (`keccak.m`), and
//! its folding prover: the same $$2^{12} \times 2^{12}$$ map at every layer
//! of every invocation, so every layer's claim about it folds into the
//! chain's accumulation (`docs/matrix-folding.md` §7).
//!
//! The map is the CART file's: [`apply`] and
//! [`crate::keccak::weight::pullback`] are the file's operations
//! (`docs/cart-format.md` §5, `crate::keccak::cart::keccak_m_artifact`),
//! [`matrix`] the parsed file, and `row_sources` (testing) the definition the file
//! is checked against; the rows, the orientation and the pins are in
//! docs/matrix-catalog.md §4.10. [`KeccakMap`] is the handle a fold
//! takes on the file.

use morps_core::F128;
use morps_field::ZipEq;
use morps_sumcheck::matrix::FoldMatrixProver;
use morps_sumcheck::matrix::{ColumnWeight, LinLift, RowWeight};

use crate::keccak::layout::{BLOCK_CELLS, STATE_VARS};
#[cfg(any(test, feature = "testing"))]
use crate::keccak::{Lane, layout::cell};

/// The 11 in-cells out-cell `(x, y, z)` reads: the definition of `m`, which
/// the file is checked against.
#[cfg(any(test, feature = "testing"))]
pub fn row_sources(x: usize, y: usize, z: usize) -> [usize; 11] {
    debug_assert!(x < 5 && y < 5 && z < 64, "row_sources: a valid state cell");
    let u = (x + 3 * y) % 5;
    let v = x;
    let r = Lane::xy(u, v).rho() as usize;
    let zr = (z + 64 - r) % 64;
    let zr1 = (zr + 63) % 64;
    let mut out = [0usize; 11];
    out[0] = cell(u, v, zr);
    for (yp, slot) in out[1..6].iter_mut().enumerate() {
        *slot = cell((u + 4) % 5, yp, zr);
    }
    for (yp, slot) in out[6..11].iter_mut().enumerate() {
        *slot = cell((u + 1) % 5, yp, zr1);
    }
    out
}

/// **The parsed `keccak.m`**, once per process: every operation on the map
/// is this file's.
pub fn matrix() -> &'static morps_cart::Matrix<'static> {
    static M: std::sync::OnceLock<morps_cart::Matrix<'static>> = std::sync::OnceLock::new();
    M.get_or_init(|| {
        let bytes = crate::keccak::cart::keccak_m_artifact().expect("keccak.m emits");
        let aligned: &'static morps_cart::AlignedBytes = Box::leak(Box::new(morps_cart::AlignedBytes::from_slice(&bytes)));
        let artifact: &'static morps_cart::Artifact<'static> = Box::leak(Box::new(morps_cart::Artifact::parse(aligned).expect("keccak.m parses")));
        artifact.matrix_named(crate::keccak::cart::KECCAK_M).expect("keccak.m is named")
    })
}

/// The 11 out-cells that read in-cell `col`, off the file; `None` for a
/// ghost column. The streaming lincheck reads a matrix by column
/// ([`ColumnWeight`]).
pub fn column_readers(col: usize) -> Option<[usize; 11]> {
    debug_assert!(col < BLOCK_CELLS, "column_readers: a block cube index");
    static BY_COLUMN: std::sync::OnceLock<Vec<Vec<u16>>> = std::sync::OnceLock::new();
    let columns = BY_COLUMN.get_or_init(|| {
        let mut columns: Vec<Vec<u16>> = std::iter::repeat_with(|| Vec::with_capacity(11)).take(BLOCK_CELLS).collect();
        matrix().walk_local(|r, c, _| columns[c as usize].push(r as u16)).expect("keccak.m stores its entries");
        columns
    });
    let readers = &columns[col];
    if readers.is_empty() {
        return None;
    }
    let mut out = [0usize; 11];
    for (slot, &r) in out.iter_mut().zip_eq(readers) {
        *slot = r as usize;
    }
    Some(out)
}

/// `m·w` over one block's cube; ghost cells are zero. On the indicator
/// vector of a state's bits this is `witness::m_state`.
pub fn apply(w: &[F128]) -> Vec<F128> {
    assert_eq!(w.len(), BLOCK_CELLS, "m: a block cube");
    matrix().apply(w).expect("the cube is the file's")
}

/// `m` as a matrix the fold engine can prove claims about: the file's
/// operations, under a zero-sized handle.
#[derive(Clone, Copy, Debug, Default)]
pub struct KeccakMap;

impl FoldMatrixProver for KeccakMap {
    fn nu_rows(&self) -> usize {
        STATE_VARS
    }
    fn nu_cols(&self) -> usize {
        STATE_VARS
    }
    fn apply(&self, w: &[F128]) -> Vec<F128> {
        apply(w)
    }
    fn apply_transpose(&self, w: &[F128]) -> Vec<F128> {
        crate::keccak::weight::pullback(w)
    }
}

/// The streamed face: the ≤11 rows that read this column, summed against
/// the row weight ([`column_readers`]).
impl ColumnWeight for KeccakMap {
    fn column_weight(&self, rows: &RowWeight<'_>, c: usize) -> F128 {
        match column_readers(c) {
            None => F128::ZERO,
            Some(srcs) => srcs.iter().fold(F128::ZERO, |a, &r| a + rows.at(r)),
        }
    }
}

/// The round map lifted into a level's cubes, with its columns, for the
/// streamed lincheck (`morps_snark::recursion::proof::lifted_map` is the dense backend's). The map
/// is `2^12 × 2^12` at every width and workload
/// (`docs/matrix-folding.md` §13.12), so its block is the low corner of
/// both cubes, offset zero.
pub fn lifted_map_lin(dims: (usize, usize)) -> LinLift<'static> {
    LinLift::low(&KeccakMap as &dyn ColumnWeight, dims.0, dims.1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keccak::layout::state_to_block;
    use crate::keccak::weight::pullback;
    use crate::keccak::witness::{m_state, random_states};
    use morps_core::testing::SplitMix;

    /// Ghost cells carry nothing: the state is 5×5 lanes in an 8×8 grid.
    fn zero_ghosts(v: &mut [F128]) {
        for c in (0..BLOCK_CELLS).filter(|&c| !crate::keccak::layout::is_live_cell(c)) {
            v[c] = F128::ZERO;
        }
    }

    /// The file's reference check (`docs/matrix-catalog.md` §4.10):
    /// `⟨m·w, v⟩ = ⟨w, mᵀ·v⟩` on random cubes, and every entry the two
    /// operations imply is operation 5's.
    #[test]
    fn apply_is_the_adjoint_of_pullback() {
        for seed in [1u64, 2, 3] {
            let mut w = SplitMix(seed).point(BLOCK_CELLS);
            let mut v = SplitMix(seed ^ 0xFFFF).point(BLOCK_CELLS);
            // `pullback` reads valid out-cells only and vanishes on
            // ghosts, so pair it against a `w` that does the same;
            // otherwise the two sides differ by ghost mass that neither
            // matrix has a row or column for.
            zero_ghosts(&mut w);
            zero_ghosts(&mut v);

            let lhs = apply(&w).iter().zip(&v).fold(F128::ZERO, |a, (l, r)| a + *l * *r);
            let rhs = w.iter().zip(&pullback(&v)).fold(F128::ZERO, |a, (l, r)| a + *l * *r);
            assert_eq!(lhs, rhs, "seed {seed}");
            let unit = |i: usize| {
                let mut e = vec![F128::ZERO; BLOCK_CELLS];
                e[i] = F128::ONE;
                e
            };
            for c in [0usize, 64, 511, 2048 + 3] {
                let column = apply(&unit(c));
                for (r, value) in column.iter().enumerate() {
                    assert_eq!(*value, matrix().entry(r as u64, c as u64), "({r}, {c})");
                }
            }
        }
    }

    /// **The map is the round map.** On the indicator vector of a
    /// state's bits, `apply` reproduces `witness::m_state` — so the
    /// matrix is Keccak's linear layer and not merely self-consistent.
    #[test]
    fn apply_matches_the_reference_round_map() {
        let bit = |block: &[u64; 64], c: usize| (block[c / 64] >> (c % 64)) & 1 == 1;
        for st in random_states(4, 7) {
            let a = st[0];
            let inp = state_to_block(&a);
            let want = state_to_block(&m_state(&a));

            let mut w = vec![F128::ZERO; BLOCK_CELLS];
            for y in 0..5 {
                for x in 0..5 {
                    for z in 0..64 {
                        if bit(&inp, cell(x, y, z)) {
                            w[cell(x, y, z)] = F128::ONE;
                        }
                    }
                }
            }
            let got = apply(&w);
            for y in 0..5 {
                for x in 0..5 {
                    for z in 0..64 {
                        let c = cell(x, y, z);
                        let expect = if bit(&want, c) { F128::ONE } else { F128::ZERO };
                        assert_eq!(got[c], expect, "cell ({x}, {y}, {z})");
                    }
                }
            }
        }
    }

    /// Ghost rows are zero rows and every valid row has exactly 11 entries
    /// (the CART file's group shape).
    #[test]
    fn the_shape_is_eleven_entries_on_valid_rows_and_nothing_elsewhere() {
        let mut ones_per_row = vec![0usize; BLOCK_CELLS];
        let mut ones_per_col = vec![0usize; BLOCK_CELLS];
        for y in 0..5 {
            for x in 0..5 {
                for z in 0..64 {
                    let srcs = row_sources(x, y, z);
                    ones_per_row[cell(x, y, z)] = srcs.len();
                    for b in srcs {
                        ones_per_col[b] += 1;
                    }
                }
            }
        }
        assert!(
            (0..BLOCK_CELLS).all(|c| ones_per_row[c] == if crate::keccak::layout::is_live_cell(c) { 11 } else { 0 }),
            "11 entries on every valid row, none on a ghost row"
        );
        // And the column count is 11 too, which is worth asserting
        // rather than assuming: `m` is 11-regular in both directions,
        // so the transpose has the same group shape as the matrix and
        // a CART file for one describes the sparsity of the other.
        assert!((0..BLOCK_CELLS).all(|c| crate::keccak::layout::is_live_cell(c) || ones_per_col[c] == 0), "no row reads a ghost cell");
        let cols: Vec<usize> = (0..BLOCK_CELLS).filter(|&c| crate::keccak::layout::is_live_cell(c)).map(|c| ones_per_col[c]).collect();
        let (lo, hi) = (*cols.iter().min().unwrap(), *cols.iter().max().unwrap());
        assert_eq!((lo, hi), (11, 11), "per-column count: {lo}..={hi}");
    }

    /// The trait wiring is the two functions, at the right dimensions.
    #[test]
    fn the_fold_prover_is_the_map() {
        let m = KeccakMap;
        assert_eq!((m.nu_rows(), m.nu_cols()), (STATE_VARS, STATE_VARS));
        let mut w = SplitMix(9).point(BLOCK_CELLS);
        zero_ghosts(&mut w);
        assert_eq!(FoldMatrixProver::apply(&m, &w), apply(&w));
        assert_eq!(FoldMatrixProver::apply_transpose(&m, &w), pullback(&w));
    }
}
