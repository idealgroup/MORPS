//! The prover: the orbit values, the residual tables, the proof, `prove_committed`.
//!
//! The row sumcheck (`docs/sumcheck-kernels.md` §8.1) holds the residual
//! weight table at full height and reads the witness off the committed
//! cells for its first [`CELL_ROUNDS`] rounds; it then compacts the folded
//! weights and gathers the witness already folded, so the two tables are
//! never both at full height.

use super::beep::{RoundSamples, SampleTables, folded_values, halves};
use super::*;
use crate::ligero::layout::SAMPLES;
use morps_core::cs::SampleAnswers;
use morps_core::mle::fold_top;
use morps_field::ZipEq;
use morps_field::kernels::Acc256;
use morps_sumcheck::sumcheck::pair_sums;

/// The sent orbit values `t_1 … t_127` for the batched system, accumulated
/// per source over all 128 and index 0 dropped (`docs/zk-lincheck.md` §3.2).
pub fn orbit_for(layout: &Layout, sources: &[&dyn ConstraintSource], lambda: F128, get_f: &mut dyn FnMut(usize, usize) -> F128) -> Vec<F128> {
    let mut t = vec![F128::ZERO; morps_field::PACKING];
    for_each_constraint(layout, sources, lambda, &mut |src, i, pow, _| {
        src.accumulate_orbit(i, pow, get_f, &mut t);
    });
    t.remove(0);
    t
}

/// The batched value `v = Σ_i w_i c_i` (mask values are zero), `w_i` the
/// batch's coefficients ([`batch_coefficients`]).
pub(super) fn batched_value(layout: &Layout, sources: &[&dyn ConstraintSource], lambda: F128) -> F128 {
    let mut v = F128::ZERO;
    for_each_constraint(layout, sources, lambda, &mut |src, i, pow, _| {
        v += pow * src.value(i);
    });
    v
}

/// Accumulate every constraint's residual weights into a dense
/// `cube_cols × n_rows` table (column-major blocks, the sumcheck layout),
/// enforcing mask-region isolation (D3). The window is set per constraint
/// and the writes go through [`ResidualTable`]
/// (`ConstraintSource::add_residual_weights`).
pub(super) fn residual_weight_table(layout: &Layout, sources: &[&dyn ConstraintSource], lambda: F128, eq: &[F128], eq_map: &F2Map) -> Vec<F128> {
    // **The column block is the committed rows**, not the `2^ν` cube
    // (`docs/sumcheck-kernels.md` §8.1): the ghost rows past `n_rows` are zero
    // in every table, so the row rounds read them as zero
    // ([`fold_column`], [`round_column`]) instead of storing them.
    let cube = layout.n_rows;
    let cube_cols = layout.cube_cols();
    let mut tab = vec![F128::ZERO; cube_cols * cube];
    {
        let mut view = ResidualTable::new(&mut tab, cube);
        for_each_constraint(layout, sources, lambda, &mut |src, i, pow, is_mask| {
            if is_mask {
                // The mask region is physical-only and its cells are
                // field and orbit cells, which have no bit form: the
                // alphabet window is the whole column block.
                view.window(cube, cube_cols, cube);
            } else {
                view.window(layout.support_rows(), layout.wit_cols, layout.p_rows());
            }
            src.add_residual_weights(i, pow, eq, eq_map, &mut view);
        });
    }
    debug_assert!(
        (0..cube_cols).all(|c| layout.is_live(c) || tab[c * cube..(c + 1) * cube].iter().all(|w| w.is_zero())),
        "an idle logical column carries residual weight"
    );
    tab
}

/// Columns per tile of the passes that read the row-major cells by column
/// (stride `msg_len`): a tile's `TILE` values of a row are read together,
/// and its column-major destination stays in cache while the source runs
/// stay long enough to amortize a cache line.
const GATHER_TILE: usize = 16;

/// The row rounds whose sums are read off the committed cells rather than
/// a witness table: `f` is only gathered once it is folded this many
/// times. Since `n_rows > 2^{ν−1}`, one fold leaves `2^{ν−1}` rows, nearly
/// as many as the cells hold; two leave at most half of them.
pub(super) const CELL_ROUNDS: usize = 2;

/// The physical (coefficient) indices of a tile's columns.
#[inline]
fn tile_phys(layout: &Layout, block: &[usize]) -> [usize; GATHER_TILE] {
    let mut phys = [0usize; GATHER_TILE];
    for (p, &c) in phys[..block.len()].iter_mut().zip_eq(block.iter()) {
        *p = layout.phys(c);
    }
    phys
}

/// Row `x` of the witness folded `log₂ e.len()` times, at a tile's
/// columns `phys`: `out[k] = Σ_y e[y]·cell(x + y·stride, phys[k])`, with `e`
/// the fold coefficients of the challenges so far
/// ([`eq_table_bound_order`]; `[1]` for the cells themselves) and `stride`
/// the folded height. A row past `n_rows` is a ghost and reads as zero.
#[inline]
fn folded_cells_row(cells: &Cells, n_rows: usize, phys: &[usize], e: &[F128], stride: usize, x: usize, out: &mut [F128]) {
    if let [_one] = e {
        if x >= n_rows {
            out.fill(F128::ZERO);
            return;
        }
        let src = cells.row(x);
        for (o, &pc) in out.iter_mut().zip_eq(phys) {
            *o = src[pc];
        }
        return;
    }
    out.fill(F128::ZERO);
    for (y, &ey) in e.iter().enumerate() {
        let r = x + y * stride;
        if r >= n_rows {
            break;
        }
        let src = cells.row(r);
        for (o, &pc) in out.iter_mut().zip_eq(phys) {
            *o += ey * src[pc];
        }
    }
}

/// **The first two row rounds' sums, from one pass over the cells.** With
/// `Q = 2^{ν−2}`, `F_i(x) = f(x + i·Q)` and `W_i(x) = w(x + i·Q)` the four
/// quarter blocks of a column (`x < Q`, a ghost row zero), round 0 pairs
/// `F_0, F_1` with `F_2, F_3`, and round 1, after the fold by `α₀`, pairs
/// `(1+α₀)F_0 + α₀F_2` with `(1+α₀)F_1 + α₀F_3`. Both rounds' sums are
/// therefore fixed combinations of block inner products `⟨·,·⟩` summed over
/// the columns, which this holds; round 1's are combined once `α₀` is known
/// ([`Self::round1`]). With `S = F_0 + F_1`, `T = F_2 + F_3` (and likewise
/// for `W`):
///
/// - `a00 = ⟨F_0,W_0⟩`, `a11 = ⟨F_1,W_1⟩`; `lead0 = ⟨F_0+F_2, W_0+W_2⟩ +
///   ⟨F_1+F_3, W_1+W_3⟩`;
/// - `p02 = ⟨F_0,W_2⟩ + ⟨F_2,W_0⟩`, `p22 = ⟨F_2,W_2⟩`;
/// - `ss = ⟨S_f,S_w⟩`, `st = ⟨S_f,T_w⟩ + ⟨T_f,S_w⟩`, `tt = ⟨T_f,T_w⟩`;
/// - `g13 = ⟨F_1,W_3⟩ + ⟨F_3,W_1⟩`, `g33 = ⟨F_3,W_3⟩`: the high halves'
///   products, for the honest checks alone (debug builds).
///
/// A row `x` whose third block row `x + 2Q` is a ghost has `F_2 = F_3 =
/// W_2 = W_3 = 0`, so it adds to `a00`, `a11`, `lead0` (as `a00 + a11`) and
/// `ss` only: when `n_rows` is near `2^{ν−1}`, almost every row.
#[derive(Clone, Copy, Default)]
pub(super) struct CellSums {
    a00: F128,
    a11: F128,
    lead0: F128,
    p02: F128,
    p22: F128,
    ss: F128,
    st: F128,
    tt: F128,
    g13: F128,
    g33: F128,
}

impl CellSums {
    fn add(self, o: Self) -> Self {
        Self {
            a00: self.a00 + o.a00,
            a11: self.a11 + o.a11,
            lead0: self.lead0 + o.lead0,
            p02: self.p02 + o.p02,
            p22: self.p22 + o.p22,
            ss: self.ss + o.ss,
            st: self.st + o.st,
            tt: self.tt + o.tt,
            g13: self.g13 + o.g13,
            g33: self.g33 + o.g33,
        }
    }

    /// Round 0's `[c₀, lead, g₁]` (`g₁` in debug builds alone).
    pub(super) fn round0(&self) -> [F128; 3] {
        [self.a00 + self.a11, self.lead0, self.p22 + self.g33]
    }

    /// Round 1's `[c₀, lead, g₁]` after the fold by `a` (`g₁` in debug
    /// builds alone): each a quadratic in `a` over the block products.
    pub(super) fn round1(&self, a: F128) -> [F128; 3] {
        let (b2, ab, a2) = ((F128::ONE + a).square(), a * (F128::ONE + a), a.square());
        [b2 * self.a00 + ab * self.p02 + a2 * self.p22, b2 * self.ss + ab * self.st + a2 * self.tt, b2 * self.a11 + ab * self.g13 + a2 * self.g33]
    }
}

/// The [`CellSums`] of the witness against the full-height weight table
/// (`w_tab`, column `c` at `c·n_rows`, of the weighted columns `cols`), at
/// `cube = 2^ν ≥ 4`. One pass over the cells in tiles of `GATHER_TILE`
/// columns, parallel over tiles, accumulated unreduced.
pub(super) fn cell_sums(layout: &Layout, cells: &Cells, w_tab: &[F128], cols: &[usize], cube: usize) -> CellSums {
    use rayon::prelude::*;
    let n_rows = layout.n_rows;
    let q = cube / 4;
    debug_assert!(q >= 1 && 2 * q < n_rows && n_rows <= cube);
    // Rows `x < full` have their third block row stored.
    let full = n_rows.saturating_sub(2 * q).min(q);
    let one = [F128::ONE];
    cols.par_chunks(GATHER_TILE)
        .map(|block| {
            let n = block.len();
            let phys = &tile_phys(layout, block)[..n];
            let mut f = [[F128::ZERO; GATHER_TILE]; 4];
            let [mut a00, mut a11, mut lead0, mut p02, mut p22, mut ss, mut st, mut tt] = [Acc256::zero(); 8];
            let (mut g13, mut g33) = (F128::ZERO, F128::ZERO);
            for x in 0..full {
                for (i, fi) in f.iter_mut().enumerate() {
                    folded_cells_row(cells, n_rows, phys, &one, 0, x + i * q, &mut fi[..n]);
                }
                for (k, &c) in block.iter().enumerate() {
                    let col = &w_tab[c * n_rows..(c + 1) * n_rows];
                    let w3 = if x + 3 * q < n_rows { col[x + 3 * q] } else { F128::ZERO };
                    let (w0, w1, w2) = (col[x], col[x + q], col[x + 2 * q]);
                    let [f0, f1, f2, f3] = [f[0][k], f[1][k], f[2][k], f[3][k]];
                    a00.mac(f0, w0);
                    a11.mac(f1, w1);
                    lead0.mac(f0 + f2, w0 + w2);
                    lead0.mac(f1 + f3, w1 + w3);
                    p02.mac(f0, w2);
                    p02.mac(f2, w0);
                    p22.mac(f2, w2);
                    let (sf, tf, sw, tw) = (f0 + f1, f2 + f3, w0 + w1, w2 + w3);
                    ss.mac(sf, sw);
                    st.mac(sf, tw);
                    st.mac(tf, sw);
                    tt.mac(tf, tw);
                    if cfg!(debug_assertions) {
                        g13 += f1 * w3 + f3 * w1;
                        g33 += f3 * w3;
                    }
                }
            }
            // The rest: the third and fourth block rows are ghosts.
            let (mut t0, mut t1) = (Acc256::zero(), Acc256::zero());
            for x in full..q {
                for (i, fi) in f[..2].iter_mut().enumerate() {
                    folded_cells_row(cells, n_rows, phys, &one, 0, x + i * q, &mut fi[..n]);
                }
                for (k, &c) in block.iter().enumerate() {
                    let col = &w_tab[c * n_rows..(c + 1) * n_rows];
                    let (w0, w1) = (col[x], col[x + q]);
                    let (f0, f1) = (f[0][k], f[1][k]);
                    t0.mac(f0, w0);
                    t1.mac(f1, w1);
                    ss.mac(f0 + f1, w0 + w1);
                }
            }
            let [a00, a11, lead0, p02, p22, ss, st, tt, t0, t1] = [a00, a11, lead0, p02, p22, ss, st, tt, t0, t1].map(|a| a.reduce());
            // A ghost-tail row's round-0 pairs are `(F_0, 0)` and `(F_1, 0)`:
            // its `lead` terms are its `c₀` terms.
            CellSums { a00: a00 + t0, a11: a11 + t1, lead0: lead0 + t0 + t1, p02, p22, ss, st, tt, g13, g33 }
        })
        .reduce(CellSums::default, CellSums::add)
}

/// Fold the weighted columns of the full-height weight table (column `c`
/// at `c·n_rows`) in place by the cell rounds' challenges `a0`, `a1`
/// ([`fold_column`] at `cube/2`, then at `cube/4`), each column's two folds
/// while it is in cache: its first `cube/4` entries are then the folded
/// column. Parallel over columns.
pub(super) fn fold_weight_columns(w_tab: &mut [F128], n_rows: usize, weighted: &[bool], cube: usize, a0: F128, a1: F128) {
    use rayon::prelude::*;
    w_tab.par_chunks_mut(n_rows).zip_eq(weighted.par_iter()).filter(|(_, live)| **live).for_each(|(w, _)| {
        fold_column(w, cube / 2, a0);
        fold_column(&mut w[..cube / 2], cube / 4, a1);
    });
}

/// Move the weight table's columns `cols` (column `c` at `c·stride`) to
/// `j·height`, keep `height` entries each, and give the rest of the
/// allocation back. In place: `j ≤ c` and `height ≤ stride`, so in
/// increasing `j` no move overwrites a column still to move.
pub(super) fn compact_weight_columns(w_tab: &mut Vec<F128>, stride: usize, cols: &[usize], height: usize) {
    debug_assert!(height <= stride);
    for (j, &c) in cols.iter().enumerate() {
        debug_assert!(j <= c, "the columns are an increasing filter");
        w_tab.copy_within(c * stride..c * stride + height, j * height);
    }
    w_tab.truncate(cols.len() * height);
    w_tab.shrink_to_fit();
}

/// The witness table of the columns `cols`, already folded by the
/// challenges whose fold coefficients are `e`: column-major, `height`
/// entries a column (the folded size), each the [`folded_cells_row`] of the
/// cells. Gathered in tiles of `GATHER_TILE` columns, parallel over tiles.
/// When `next`, each tile also returns the next round's sums against the
/// compacted weight table `w_tab` (stride `height`), while the tile is in
/// cache.
pub(super) fn gather_folded(layout: &Layout, cells: &Cells, w_tab: &[F128], cols: &[usize], e: &[F128], height: usize, next: bool) -> (Vec<F128>, [F128; 2]) {
    use rayon::prelude::*;
    let mut f_tab = vec![F128::ZERO; cols.len() * height];
    let sums = f_tab
        .par_chunks_mut(GATHER_TILE * height)
        .zip_eq(w_tab.par_chunks(GATHER_TILE * height))
        .zip_eq(cols.par_chunks(GATHER_TILE))
        .map(|((f_tile, w_tile), block)| {
            let n = block.len();
            let phys = tile_phys(layout, block);
            let mut row = [F128::ZERO; GATHER_TILE];
            for x in 0..height {
                folded_cells_row(cells, layout.n_rows, &phys[..n], e, height, x, &mut row[..n]);
                for (k, &v) in row[..n].iter().enumerate() {
                    f_tile[k * height + x] = v;
                }
            }
            if !next {
                return [F128::ZERO; 2];
            }
            f_tile
                .chunks(height)
                .zip_eq(w_tile.chunks(height))
                .map(|(f, w)| round_column(f, w, height / 2))
                .fold([F128::ZERO; 2], |a, b| [a[0] + b[0], a[1] + b[1]])
        })
        .reduce(|| [F128::ZERO; 2], |a, b| [a[0] + b[0], a[1] + b[1]]);
    (f_tab, sums)
}

/// Where one constraint's statement data sits in [`Stated`]: its claimed
/// value, and its rank-1 point and slot weights when it has one.
pub(super) struct StatementSlots {
    pub(super) value: usize,
    pub(super) rank1: Option<std::ops::Range<usize>>,
}

/// Each constraint's statement data in the verifier's domain, at the
/// positions [`StatementSlots`] names.
pub(super) struct Stated<V> {
    pub(super) elems: Vec<V>,
    pub(super) slots: Vec<StatementSlots>,
}

impl<V: Arith> Stated<V> {
    /// The statement data as the constraints hold it: per constraint, its
    /// claimed value, then its rank-1 point and weights.
    pub(super) fn of(sources: &[&dyn ConstraintSource<V>]) -> Self {
        let (mut elems, mut slots) = (Vec::new(), Vec::new());
        for src in sources {
            for i in 0..src.len() {
                let value = elems.len();
                elems.push(src.value(i));
                let rank1 = src.rank_one(i).map(|g| {
                    let start = elems.len();
                    elems.extend(src.values(i).into_iter().take(g.n_row_vars + g.n_col_vars + morps_field::PACKING));
                    start..elems.len()
                });
                slots.push(StatementSlots { value, rank1 });
            }
        }
        Self { elems, slots }
    }
}

/// A pure zk-Ligero proof.
#[derive(Clone, Debug)]
#[cfg(any(test, feature = "testing"))]
pub struct Proof {
    /// The ring-switch message, the `w` orbit values `t_i = Σ_cells f·A_i`
    /// (`docs/packing-field.md` §3).
    pub orbit: Vec<F128>,
    /// Per round, the wire pair `[c₀, c₂]` of the shared
    /// [`RoundPair`] kind; `c₁ = σ + c₂` is chained from the running
    /// claim ([`morps_core::round::sum_round`]).
    pub rounds: Vec<[F128; 2]>,
    /// The answers of rounds `2 … ν`'s samples, one [`SampleAnswers`] a
    /// round (`docs/beep-opening.md` §3.2); round 1's are the commitment's.
    pub answers: Vec<[F128; 4]>,
    /// The row RLC `ū`, `K = cube + q` entries.
    pub u_bar: Vec<F128>,
    /// Query-phase proof-of-work nonce (0 when no grinding is required).
    pub pow_nonce: u64,
    /// Each row round's proof-of-work nonce, in round order; empty when
    /// the fold does not grind.
    pub fold_nonces: Vec<u64>,
    /// The trailer: the distinct queried columns, ascending by position
    /// (positions are squeezed, not sent), and their sibling paths up to the
    /// cap, flat. The cap is the commitment's.
    pub opened: morps_core::query::Opened,
    /// Bytes one column's symbols take on the wire
    /// ([`Layout::leaf_symbol_bytes`]: 16 a row).
    /// Accounting only, neither checked nor absorbed: [`ColumnData`] holds
    /// `F128`s where the wire carries `w` bits.
    pub leaf_symbol_bytes: usize,
}

/// [`prove_committed`] with its proof decoded from the handle's log beside
/// the trailer.
#[cfg(test)]
pub(crate) fn prove_decoded(
    cmt: &Committed,
    sample: &[F128; SAMPLES],
    sources: &[&dyn ConstraintSource],
    n_queries: usize,
    grind: Grind,
    p: &mut Prover<Plain>,
) -> Proof {
    let start = p.log().len();
    let opened = prove_committed(cmt, sample, sources, n_queries, grind, p);
    let dims = cmt.layout.opening_dims(n_queries, grind);
    let mut r = morps_core::wire::ProofReader::new(&p.log()[start..]);
    Proof::decode(&mut r, &dims, cmt.layout.leaf_symbol_bytes(), &opened).expect("the opening decodes")
}

/// One column's fold by `a` at `half`, the entries past the column's
/// stored length being zero: `f[x] ← f[x] + a·(f[x] + f[x + half])`.
#[inline]
pub(super) fn fold_column(f: &mut [F128], half: usize, a: F128) {
    let full = half.min(f.len().saturating_sub(half));
    let (lo, hi) = f.split_at_mut(half);
    morps_field::kernels::fold_halves(&mut lo[..full], &hi[..full], a);
    let scale = F128::ONE + a;
    for v in &mut lo[full..] {
        *v *= scale;
    }
}

/// One column's round contributions `[c₀, lead]` at `half` (`c₀ = Σ f_lo·w_lo`,
/// `lead = Σ (f_lo+f_hi)(w_lo+w_hi)`), with the same zero past the stored
/// length, accumulated unreduced. The round's `g(1) = Σ f_hi·w_hi` is not
/// needed: it is the claim plus `c₀` ([`debug_g1_column`]).
#[inline]
pub(super) fn round_column(f: &[F128], w: &[F128], half: usize) -> [F128; 2] {
    let full = half.min(f.len().saturating_sub(half));
    let [c0, lead] = pair_sums(&f[..full], &f[half..half + full], &w[..full], &w[half..half + full]);
    // Past the stored length `f_hi = w_hi = 0`: both sums take `f·w`.
    let mut tail = Acc256::zero();
    for (&fv, &wv) in f[full..half].iter().zip_eq(&w[full..half]) {
        tail.mac(fv, wv);
    }
    let tail = tail.reduce();
    [c0 + tail, lead + tail]
}

/// A column's `g(1) = Σ f_hi·w_hi` at `half`: the honest checks' only use of
/// it, so debug builds alone compute it.
#[cfg(debug_assertions)]
fn debug_g1_column(f: &[F128], w: &[F128], half: usize) -> F128 {
    let full = half.min(f.len().saturating_sub(half));
    (0..full).fold(F128::ZERO, |acc, x| acc + f[x + half] * w[x + half])
}

/// Pairs a block of [`fold_and_round_column`] takes: its four quarter runs of
/// both tables stay in L1 between the fold and the sums.
const FUSE_BLOCK: usize = 256;

/// [`fold_column`] of both tables at `half` by `a`, and the next round's
/// [`round_column`] at `half / 2`, in one pass a block at a time: each block
/// folds the matching runs of the first and second quarters
/// ([`morps_field::kernels::fold_halves`]), then sums them while they are in cache. The
/// column has no entry past its stored length (`f.len() = 2·half`): every
/// fold after the first.
#[inline]
fn fold_and_round_column(f: &mut [F128], w: &mut [F128], half: usize, a: F128) -> [F128; 2] {
    debug_assert!(f.len() == 2 * half && w.len() == 2 * half && half >= 2);
    let q = half / 2;
    let (fl, fh) = f.split_at_mut(half);
    let (wl, wh) = w.split_at_mut(half);
    let (mut c0, mut lead) = (F128::ZERO, F128::ZERO);
    let mut x0 = 0;
    while x0 < q {
        let b = FUSE_BLOCK.min(q - x0);
        for (lo, hi) in [(&mut *fl, &*fh), (&mut *wl, &*wh)] {
            morps_field::kernels::fold_halves(&mut lo[x0..x0 + b], &hi[x0..x0 + b], a);
            morps_field::kernels::fold_halves(&mut lo[q + x0..q + x0 + b], &hi[q + x0..q + x0 + b], a);
        }
        let [s0, s2] = pair_sums(&fl[x0..x0 + b], &fl[q + x0..q + x0 + b], &wl[x0..x0 + b], &wl[q + x0..q + x0 + b]);
        c0 += s0;
        lead += s2;
        x0 += b;
    }
    [c0, lead]
}

/// Fold the row tables at the current `size` by `a`; the next round's sums
/// from the same pass ([`fold_and_round_column`]; the first fold, which may
/// read ghost rows, folds then sums; the last leaves an empty round, zero).
fn fold_row_tables(f_tab: &mut [F128], w_tab: &mut [F128], height: usize, size: usize, a: F128) -> [F128; 2] {
    use rayon::prelude::*;
    let half = size / 2;
    let len = height.min(size);
    f_tab
        .par_chunks_mut(height)
        .zip_eq(w_tab.par_chunks_mut(height))
        .map(|(f, w)| {
            let (f, w) = (&mut f[..len], &mut w[..len]);
            if len == size && half >= 2 {
                return fold_and_round_column(f, w, half, a);
            }
            fold_column(f, half, a);
            fold_column(w, half, a);
            round_column(&f[..half], &w[..half], half / 2)
        })
        .reduce(|| [F128::ZERO; 2], |a, b| [a[0] + b[0], a[1] + b[1]])
}

/// Prove against an existing commitment, in the phases of the typed channel
/// ([`crate::msg::OPENING_SWITCH`], a [`crate::msg::ROW_ROUND`] per row
/// round, [`crate::msg::OPENING_ROW`], [`crate::msg::COLUMN_ROUNDS`],
/// [`crate::msg::OPENING_QUERY`]) at `Plain`: the mask lives in the committed
/// grid (`docs/zk-lincheck.md` §4). Each row round grinds `grind.fold` bits
/// after its pair (`docs/pcs-interface.md` §9).
///
/// The messages go on the handle's log. Returns the proof file's trailer
/// ([`morps_core::query::Opened`]).
///
/// The handle must already bind the commitment, its sample at the points
/// `sample` ([`super::send_sample`]) and every value the opening proves; the
/// schedule starts at `λ` (`docs/transcript.md` rule 5). After each row round
/// but the last come the next round's samples and this round's batch, after
/// `ū` the last batch (`docs/beep-opening.md` §3.2).
pub fn prove_committed(
    cmt: &Committed,
    sample: &[F128; SAMPLES],
    sources: &[&dyn ConstraintSource],
    n_queries: usize,
    grind: Grind,
    p: &mut Prover<Plain>,
) -> morps_core::query::Opened {
    let grind_bits = grind.query;
    let layout = &cmt.layout;
    // The query budget is the mask region's; with none, `q` is 0 and
    // there is nothing to cover.
    assert!(!layout.masks() || n_queries + layout.sample_values() <= layout.q, "q must cover the queries and the samples' row values (D1)");
    assert_eq!(cmt.cap_depth, layout.cap_depth(n_queries), "commitment was formed for a different query count (cap depth mismatch)");
    let nu = layout.nu();
    let nu_c = layout.nu_cols();
    let cube = 1usize << nu;
    // The column block of the row sumcheck's tables: the committed rows,
    // the ghost rows `[n_rows, 2^ν)` read as zero rather than stored
    // (`docs/sumcheck-kernels.md` §8.1). Since `n_rows > 2^{ν−1}`, only the
    // first round and the first fold see a ghost row.
    let height = layout.n_rows;
    let msg_len = layout.msg_len();

    let lambda = p.challenge();

    morps_core::probe::mark("pcs.open.orbit");
    let v = batched_value(layout, sources, lambda);
    let orbit = orbit_for(layout, sources, lambda, &mut |r, c| cmt.cells.get(r, layout.phys(c)));
    // **The derivation** (`docs/zk-lincheck.md` §3.2), the prover's half:
    // the field part of the batch is not in `t` and not separately on the
    // wire, so both sides read it off the inverse-Frobenius sum of `t`
    // against the batched value. With `B` the bit part, `t` honest gives
    // `orbit_check(t) = Σ_{i≥1} t_i^{2^{-i}} = B + t*_0` and `B + F = v`, so
    // `V_field = F + t*_0`, the value the residual claim is raised by.
    let v_field = orbit_check(&morps_cart::affine::Native, &orbit) + v;

    // Head: `t` and the r'' squeeze.
    let rpp = p.run_phase(OPENING_SWITCH, 0, |k| {
        let (head, rest) = orbit.split_at(SHatHead::ARITY);
        k.clear_message(SHatHead::new(head.try_into().expect("seven orbit values lead the run")));
        for chunk in rest.as_chunks::<{ SHat::ARITY }>().0.iter() {
            k.clear_message(SHat::new(*chunk));
        }
        (0..morps_field::LOG_PACKING).map(|_| k.challenge()).collect::<Vec<F128>>()
    });
    let mut eq = eq_table(&rpp);
    // `s₀ + V_field`, `s₀ = Σ_{i≥1} eq(r'',i)·t_i` the orbit message's
    // `r''`-projection: the residual table carries the field weights, so the
    // claim it starts from carries the field part (`docs/zk-lincheck.md`
    // §3.2). Index 0 is not projected: `A_0` enters the residual weight at
    // 1, the table's entry 0 from here on.
    let s0 = morps_field::dot(&orbit, &eq[1..]);
    eq[0] = F128::ONE;
    let eq_map = lambda_map(&eq);

    // Per-column sumcheck tables over the ν-cube (ghost rows zero),
    // from the sources' own residual weights (rank-1 sources never
    // materialize slot vectors, and fill whole columns at once).
    morps_core::probe::mark("pcs.open.wtab");
    let wtab_full = residual_weight_table(layout, sources, lambda, &eq, &eq_map);
    // Columns with any weight; a column summing to identically zero
    // contributes nothing to any message and is safely dropped.
    let cols: Vec<usize> = (0..layout.cube_cols()).filter(|&c| wtab_full[c * height..(c + 1) * height].iter().any(|w| !w.is_zero())).collect();
    let weighted: Vec<bool> = (0..layout.cube_cols()).map(|c| cols.binary_search(&c).is_ok()).collect();
    let mut w_tab = wtab_full;
    morps_core::probe::mark("pcs.open.rows");

    // The ν row rounds, one phase each (`docs/pcs-interface.md` §9): the
    // pair, then — when the fold grinds — the nonce, ground on the
    // transcript as it stands after the pair so that the challenge after
    // `α_i`, the other half of the round's digest, has its lane-1 bits
    // clear; then `α_i` and that challenge.
    let ground = grind.fold > 0;
    let mut size = cube;
    let mut claim = s0 + v_field;
    let mut alphas: Vec<F128> = Vec::with_capacity(nu);
    // **The first `CELL_ROUNDS` rounds read the witness off the cells**
    // (`docs/sumcheck-kernels.md` §8.1): one pass over the cells and the
    // full-height weight table gives round 0's sums and the block products
    // round 1's are made of ([`CellSums`]). After `α₁` the weight table folds
    // twice in place and is compacted to `2^{ν−2}` rows a column, and the
    // witness is gathered already folded, so the two tables never both
    // exist at full height. Every later round's sums come out of the fold
    // that opens it. Below two rounds the witness is gathered unfolded.
    let cell_rounds = if nu >= CELL_ROUNDS { CELL_ROUNDS } else { 0 };
    let mut f_tab: Vec<F128> = Vec::new();
    let mut height = layout.n_rows;
    let mut cell_sums_01 = CellSums::default();
    // Compact the weights to the folded height, gather the witness folded
    // by `alphas`, and — when `next` — the next round's sums.
    let gather = |w_tab: &mut Vec<F128>, alphas: &[F128], next: bool| {
        // `2^{ν−k}` rows after `k ≥ 1` folds; `n_rows` with none.
        let folded = if alphas.is_empty() { layout.n_rows } else { cube >> alphas.len() };
        compact_weight_columns(w_tab, layout.n_rows, &cols, folded);
        let (f, sums) = gather_folded(layout, &cmt.cells, w_tab, &cols, &eq_table_bound_order(alphas), folded, next);
        (f, sums, folded)
    };
    // **The samples** (`docs/beep-opening.md` §3.1): the current round's
    // points, answers and words (its rows' values, folded by the challenges
    // so far), and the tables of the rounds whose batch is drawn.
    let zrow = |z: F128| (0..nu_c).fold(z, |x, _| x.square());
    let mut words: [Vec<F128>; SAMPLES] = sample.map(|z| folded_values(layout, &cmt.cells, z, &[]));
    let mut current = RoundSamples { z: *sample, b: [0, 1].map(|s| halves(&words[s], zrow(sample[s]))) };
    let mut tables = SampleTables::default();
    #[cfg(debug_assertions)]
    let mut cell_g1 = F128::ZERO;
    let mut sums = if cell_rounds == 0 {
        // At `ν ≤ 1` the committed rows fill the cube (`n_rows > 2^{ν−1}`),
        // so the gather's sums are round 0's.
        debug_assert_eq!(layout.n_rows, cube);
        let (f, s, h) = gather(&mut w_tab, &[], nu > 0);
        (f_tab, height) = (f, h);
        s
    } else {
        cell_sums_01 = cell_sums(layout, &cmt.cells, &w_tab, &cols, cube);
        let [c0, lead, _g1] = cell_sums_01.round0();
        #[cfg(debug_assertions)]
        {
            cell_g1 = _g1;
        }
        [c0, lead]
    };
    for i in 0..nu {
        let [s0, sl] = tables.sums();
        let [c0, lead] = [sums[0] + s0, sums[1] + sl];
        // `g(1) = Σ f_hi·w_hi` is the claim plus `c₀`; debug builds compute
        // it to check the tables against the claim.
        #[cfg(debug_assertions)]
        let g1 = {
            let g1 = if i < cell_rounds {
                cell_g1
            } else {
                f_tab.chunks(height).zip_eq(w_tab.chunks(height)).fold(F128::ZERO, |acc, (f, w)| acc + debug_g1_column(&f[..size], &w[..size], size / 2))
            };
            let g1 = g1 + tables.g1();
            morps_core::honest_assert_eq!(c0 + g1, claim, "chaining must hold honestly");
            g1
        };
        // The wire is `[c₀, c₂]` and `c₁ = σ + c₂` is recovered
        // (`morps_core::round::sum_round`): `σ = g(0) + g(1) = c₁ + c₂`, so
        // the dropped coefficient is `c₀+g₁+lead`.
        let a = p.run_phase(ROW_ROUND, ground as usize, |k| {
            k.clear_message(RoundPair::new([c0, lead]));
            if ground {
                let nonce = k.snapshot().grind_second(FoldNonce::TAG, grind.fold);
                k.clear_message(FoldNonce::new([F128::from_u128(nonce as u128)]));
            }
            let a = k.challenge();
            if ground {
                let c = k.challenge();
                morps_core::honest_assert!(morps_core::transcript::grind_ok(c, grind.fold), "the ground nonce clears lane 1 of the challenge after α");
            }
            a
        });
        let (c1, next) = morps_core::round::sum_round(&claim, &[c0, lead], &a);
        #[cfg(debug_assertions)]
        morps_core::honest_assert_eq!(c1, c0 + g1 + lead, "pcs opening head: the wire's recovery disagrees");
        let _ = c1;
        claim = next;
        alphas.push(a);
        tables.fold(a);
        for w in &mut words {
            let half = w.len() / 2;
            fold_column(w, half, a);
            w.truncate(half);
        }
        // The next round's samples, then this round's batch
        // (`docs/beep-opening.md` §3.2 rows 5–6).
        if i + 1 < nu {
            let (z, next_words, gamma) = p.run_phase(morps_core::cs::SAMPLE, 1, |k| {
                let z = [k.challenge(), k.challenge()];
                let next_words = z.map(|z| folded_values(layout, &cmt.cells, z, &alphas));
                let [b1, b2] = [0, 1].map(|s| halves(&next_words[s], zrow(z[s])));
                k.clear_message(SampleAnswers::new([b1[0], b1[1], b2[0], b2[1]]));
                (z, next_words, [k.challenge(), k.challenge()])
            });
            claim += current.claim(&a, &gamma);
            for (s, w) in std::mem::replace(&mut words, next_words).into_iter().enumerate() {
                tables.push(w, current.z[s], gamma[s], nu_c);
            }
            current = RoundSamples { z, b: [0, 1].map(|s| halves(&words[s], zrow(z[s]))) };
        }
        // The challenge folds the tables; before every round but the first
        // the same pass yields that round's sums. The last challenge — it
        // is squeezed after the last message — is folded too, and that fold
        // leaves the two column vectors the column rounds run on
        // (`docs/zk-lincheck.md` §3.3): `w_tab[j]` is `μ(j) = W̃′_j(α)` and
        // `f_tab[j]` is `ū_{phys(j)}` restricted to the gathered columns.
        let next = i + 1 < nu;
        if i + 1 < cell_rounds {
            // Round 1's sums: the block products combined at `α₀`.
            let [c0, lead, _g1] = cell_sums_01.round1(a);
            sums = [c0, lead];
            #[cfg(debug_assertions)]
            {
                cell_g1 = _g1;
            }
        } else if i + 1 == cell_rounds {
            // The last cell round's fold: both folds of the weights, then
            // compact, gather folded, and the next round's sums from the
            // same pass.
            fold_weight_columns(&mut w_tab, layout.n_rows, &weighted, cube, alphas[0], alphas[1]);
            let (f, s, h) = gather(&mut w_tab, &alphas, next);
            (f_tab, sums, height) = (f, s, h);
        } else {
            sums = fold_row_tables(&mut f_tab, &mut w_tab, height, size, a);
        }
        size /= 2;
    }
    {
        debug_assert_eq!(size, 1, "the row rounds bind every row variable");

        // ū: the full rows (all message slots) folded with the same
        // challenges, `ū_j = Σ_x coeffs[x]·f(x, j)` with the fold-coefficient
        // table (ghost rows are zero and drop out). A gathered column's entry
        // is its folded table's; the rest — the columns the weight filter
        // dropped and the query block — take one coefficient pass over the
        // rows. It is sent before the column rounds, which run on it
        // (`docs/pcs-interface.md` §3.3, §9): a dropped column has
        // `μ(j) = 0` and contributes nothing to the *sum*, but its `ū` entry
        // still moves every round's univariate once the column bits start
        // mixing, and the terminal's `ũ(ξ)` is over the whole cube.
        morps_core::probe::mark("pcs.open.ubar");
        let coeffs = eq_table_bound_order(&alphas);
        let mut u_bar = vec![F128::ZERO; msg_len];
        let mut gathered = vec![false; msg_len];
        for (j, &c) in cols.iter().enumerate() {
            let pc = layout.phys(c);
            u_bar[pc] = f_tab[j * height];
            gathered[pc] = true;
        }
        let rest: Vec<usize> = (0..msg_len).filter(|&pc| !gathered[pc]).collect();
        if !rest.is_empty() {
            let mut acc = vec![Acc256::zero(); rest.len()];
            for (x, &cx) in coeffs[..layout.n_rows].iter().enumerate() {
                let row = cmt.cells.row(x);
                for (a, &pc) in acc.iter_mut().zip_eq(&rest) {
                    a.mac(cx, row[pc]);
                }
            }
            for (a, &pc) in acc.iter().zip_eq(&rest) {
                u_bar[pc] = a.reduce();
            }
        }
        #[cfg(debug_assertions)]
        for (j, &c) in cols.iter().enumerate() {
            let pc = layout.phys(c);
            let direct = (0..layout.n_rows).fold(F128::ZERO, |acc, x| acc + coeffs[x] * cmt.cells.row(x)[pc]);
            debug_assert_eq!(u_bar[pc], direct, "a gathered column's folded table is its ū entry (column {j})");
        }
        // ū in whole chunks: the layout rounds `q` so that `K` fills them.
        let chunks = ubar_msgs(msg_len);
        assert_eq!(chunks * UBar::ARITY, msg_len, "the row ū fills its last UBar message (Layout::msg_len)");
        let gamma = p.run_phase(OPENING_ROW, chunks, |k| {
            let (chunks, rest) = u_bar.as_chunks::<{ UBar::ARITY }>();
            debug_assert!(rest.is_empty(), "asserted above: the row fills its chunks");
            for e in chunks {
                k.clear_message(UBar::new(*e));
            }
            [k.challenge(), k.challenge()]
        });
        // The last round's batch, from `ū`'s digest (§3.2 row 7).
        claim += current.claim(alphas.last().expect("ν ≥ 2"), &gamma);
        for (s, w) in words.into_iter().enumerate() {
            tables.push(w, current.z[s], gamma[s], nu_c);
        }

        // The column cube: `μ` zero-extended from the weighted columns,
        // `u` the whole of `ū` over the **live** cube columns. An idle
        // alignment column is zero on both sides, exactly like a column
        // past `cube_cols` — it has no coefficient to read.
        let cube_cols = layout.cube_cols();
        let mut mu = vec![F128::ZERO; 1usize << nu_c];
        for (j, &c) in cols.iter().enumerate() {
            mu[c] = w_tab[j * height];
        }
        // The samples' column weights `B(c)` (`docs/beep-opening.md` §3.1).
        tables.add_columns(&mut mu);
        // The row tables are spent: their folded entries are `μ` and `ū`.
        drop(f_tab);
        drop(w_tab);
        let mut uc = vec![F128::ZERO; 1usize << nu_c];
        for (c, u) in uc.iter_mut().enumerate().take(cube_cols) {
            if layout.is_live(c) {
                *u = u_bar[layout.phys(c)];
            }
        }
        // The query padding past the live columns (§3.4 item 2).
        let qs = layout.q_block_start();
        uc[cube_cols..cube_cols + layout.q_len()].copy_from_slice(&u_bar[qs..qs + layout.q_len()]);
        // The column rounds: the same degree-2 engine, the same
        // `[c₀, c₂]` wire and `c₁` recovery, binding the column bits in
        // the order the row rounds bound theirs (top bit first, so the
        // point `ξ` is the challenges reversed).
        morps_core::probe::mark("pcs.open.cols");
        p.run_phase(COLUMN_ROUNDS, nu_c, |k| {
            k.clear_sum_rounds::<RoundPair>("pcs opening columns", nu_c, claim, |_round, prev, claim| {
                if let Some(a) = prev {
                    fold_top(&mut mu, a);
                    fold_top(&mut uc, a);
                }
                let half = mu.len() / 2;
                let [c0, lead] = pair_sums(&mu[..half], &mu[half..], &uc[..half], &uc[half..]);
                // `g(1)`, for the honest checks alone (it is the claim plus `c₀`).
                let honest = cfg!(debug_assertions).then(|| {
                    let g1 = mu[half..].iter().zip_eq(&uc[half..]).fold(F128::ZERO, |acc, (&m, &u)| acc + m * u);
                    morps_core::honest_assert_eq!(c0 + g1, claim, "column chaining must hold honestly");
                    c0 + g1 + lead
                });
                (RoundPair::new([c0, lead]), honest)
            })
        });
    }

    // Tail: the grind nonce (D6: after every message, before the
    // positions), then the positions, the first of which carries the grind
    // bits in its high lane. The row half ends with the column rounds, the
    // query half starts with the nonce.
    morps_core::probe::mark("pcs.open.grind");
    let squeezed = p.run_phase(OPENING_QUERY, 0, |k| {
        // **Grinding on the transcript** (`docs/hash-function.md` §5.1):
        // the nonce is searched on copies of the sponge as it stands
        // before it, one permutation a candidate, and the winner is sent
        // as the message it is — so the first challenge squeezed after it
        // is the one whose lane 1 was ground.
        let nonce = k.snapshot().grind(PowNonce::TAG, grind_bits);
        k.clear_message(PowNonce::new([F128::from_u128(nonce as u128)]));
        // Positions may repeat (≤ n_queries ≤ q distinct in any case, so
        // the per-row GRS masking budget is respected; repeats only waste
        // query soundness, which the caller's n_queries accounting must
        // tolerate). The proof carries the distinct columns once,
        // ascending, with fixed-shape paths up to the cap.
        //
        // Squeezed here and reduced by `squeezed_positions` and
        // `wire_positions`; the trailer's reader expands the columns back to
        // squeeze order by the same `wire_positions`
        // (`morps_core::query::Advice::open`).
        let squeezes: Vec<F128> = (0..n_queries).map(|_| k.challenge()).collect();
        morps_core::honest_assert!(morps_core::transcript::grind_ok(squeezes[0], grind_bits), "the ground nonce clears lane 1 of the first query challenge");
        squeezed_positions(layout, &squeezes)
    });

    morps_core::probe::mark("pcs.open.columns");
    let (columns, cap_paths) = cmt.open_columns(&wire_positions(&squeezed));
    morps_core::query::Opened { columns, siblings: cap_paths }
}
