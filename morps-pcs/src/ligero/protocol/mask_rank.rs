//! The mask block's rank (`docs/zk-lincheck.md` §4.5, step 2): the
//! `F₂`-linear map from the mask cells on the R2/R3 kernel and the random
//! row's cells at the mask columns to the `ν` row-round pairs and `ū` at the
//! two mask columns, at fixed challenges, through the prover's
//! own residual table and row-round kernel; and Lemma A's matrix, the query
//! padding's map to the queried symbols and the samples' row values
//! (`docs/beep-opening.md` §5.3, [`sample_padding_rank`]). Test support only.

use morps_core::testing::SplitMix;
use morps_field::ZipEq;

use super::open::{fold_column, residual_weight_table, round_column};
use super::*;
use crate::ligero::commit::row_parity;
use crate::ligero::layout::{R2_ADJUST_ROW, R3_ADJUST_ROW};

/// What [`mask_block_rank`] measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaskRank {
    /// `F₂`-rank of the span of the sampled images.
    pub rank: usize,
    /// `128·(2ν + 1)`: §4.5's claim, and an upper bound (the
    /// hyperplane relation `Σ_c μ(c)·ū_c = g_ν(α_ν)` holds on every image).
    pub target: usize,
    /// Images sampled.
    pub samples: usize,
}

/// The mask block's `F₂`-rank on `layout` at challenges `(λ, α)` drawn
/// from `seed` and then held fixed ([`mask_block_rank_at`]).
///
/// # Panics
///
/// On a layout without a mask region.
pub fn mask_block_rank(layout: &Layout, seed: u64) -> MaskRank {
    let mut rng = SplitMix(seed);
    let lambda = rng.f128();
    let rpp = rng.point(morps_field::LOG_PACKING);
    let alphas = rng.point(layout.nu());
    rank_on(layout, lambda, &rpp, &alphas, rng)
}

/// The mask block's `F₂`-rank on `layout` at the batching challenge `lambda`
/// and the row challenges `alphas` (in binding order: `alphas[0]` binds the
/// most significant row bit, the doc's `α₁`). `r''` does not enter: the mask
/// cells carry no orbit weight. The domain is sampled from `seed`.
///
/// The domain is spanned by sampling, not by a basis: each sample draws the
/// mask cells as the commitment does (uniform on every support row, then the
/// R2 and R3 corrections added onto rows [`R2_ADJUST_ROW`] and
/// [`R3_ADJUST_ROW`]), which is a uniform element of
/// the R2/R3 kernel, and the random row's cells at the mask columns uniform
/// in `L`. Every image lies in the map's image, so the rank found is a lower
/// bound on the image's dimension; reaching `target` proves full rank at
/// these challenges. Sampling stops at `target` or after `target + 64`
/// samples (a deficient image is then reported with probability
/// `1 − 2^{-64}`).
///
/// `docs/zk-lincheck.md` §4.5's theorem specializes the challenges to
/// `α = 0`, where the block is full rank at every admitted shape;
/// `the_mask_block_is_full_at_the_origin` runs this function there.
///
/// # Panics
///
/// On a layout without a mask region, or `alphas.len() != ν`.
pub fn mask_block_rank_at(layout: &Layout, lambda: F128, alphas: &[F128], seed: u64) -> MaskRank {
    let mut rng = SplitMix(seed);
    // `r''` only shapes the bit-weighted species, of which the mask region
    // has none; any value does.
    let rpp = rng.point(morps_field::LOG_PACKING);
    rank_on(layout, lambda, &rpp, alphas, rng)
}

fn rank_on(layout: &Layout, lambda: F128, rpp: &[F128], alphas: &[F128], mut rng: SplitMix) -> MaskRank {
    assert!(layout.masks(), "the mask block is a mask region's");
    let (nu, n) = (layout.nu(), layout.n_rows);
    assert_eq!(alphas.len(), nu, "one row challenge per row variable");
    let support = layout.support_rows();
    let rr = layout.random_row().expect("a mask region has a random row");
    let eq = eq_table(rpp);
    let wtab = residual_weight_table(layout, &[], lambda, &eq, &lambda_map(&eq));
    // The mask columns, `Z₁` then `Z₂`, as logical cube columns (the
    // residual table's index).
    let cols = [layout.z1_col(), layout.z2_col()];
    let w_cols: Vec<Vec<F128>> = cols.iter().map(|&c| wtab[c * n..(c + 1) * n].to_vec()).collect();
    let coeffs = eq_table_bound_order(alphas);

    let outputs = 2 * nu + 2;
    let target = 128 * (outputs - 1);
    let words = 2 * outputs;
    let mut basis: Vec<Option<Vec<u64>>> = vec![None; 64 * words];
    let (mut rank, mut samples) = (0usize, 0usize);
    while rank < target && samples < target + 64 {
        samples += 1;
        // The mask cells on the R2/R3 kernel, as `commit_from` draws them.
        let mut f = [vec![F128::ZERO; n], vec![F128::ZERO; n]];
        let (mut d1, mut d2) = (F128::ZERO, F128::ZERO);
        let [f0, f1] = &mut f;
        for (r, (a, b)) in f0[..support].iter_mut().zip_eq(&mut f1[..support]).enumerate() {
            *a = rng.f128();
            *b = rng.f128();
            d1 += *a;
            if row_parity(r) {
                d2 += *b;
            }
        }
        f[0][R2_ADJUST_ROW] += d1;
        f[1][R3_ADJUST_ROW] += d2;
        // The random row's cells at the mask columns.
        for col in &mut f {
            col[rr] = rng.f128();
        }
        // ū at the mask columns, before the tables fold.
        let u: Vec<F128> = f.iter().map(|col| col.iter().zip_eq(&coeffs[..n]).fold(F128::ZERO, |a, (&v, &c)| a + v * c)).collect();
        // The row rounds, as `prove_committed` runs them on these columns.
        let mut w = w_cols.clone();
        let mut out: Vec<F128> = Vec::with_capacity(outputs);
        let mut size = 1usize << nu;
        for (i, &a_prev) in std::iter::once(&F128::ZERO).chain(&alphas[..nu - 1]).enumerate() {
            if i > 0 {
                let half = size / 2;
                for (fc, wc) in f.iter_mut().zip_eq(w.iter_mut()) {
                    let len = fc.len().min(size);
                    fold_column(&mut fc[..len], half, a_prev);
                    fold_column(&mut wc[..len], half, a_prev);
                }
                size = half;
            }
            let half = size / 2;
            let (mut c0, mut lead) = (F128::ZERO, F128::ZERO);
            for (fc, wc) in f.iter().zip_eq(&w) {
                let len = n.min(size);
                let [a, l] = round_column(&fc[..len], &wc[..len], half);
                c0 += a;
                lead += l;
            }
            out.push(c0);
            out.push(lead);
        }
        out.extend(u);
        let mut v: Vec<u64> = out
            .iter()
            .flat_map(|e| {
                let b = e.to_u128();
                [b as u64, (b >> 64) as u64]
            })
            .collect();
        // Reduce against the basis, highest bit first.
        while let Some(i) = (0..words).rev().find(|&i| v[i] != 0) {
            let p = 64 * i + 63 - v[i].leading_zeros() as usize;
            match &basis[p] {
                Some(b) => v.iter_mut().zip_eq(b).for_each(|(x, y)| *x ^= y),
                None => {
                    basis[p] = Some(v);
                    rank += 1;
                    break;
                }
            }
        }
    }
    MaskRank { rank, target, samples }
}

/// **Lemma A's matrix** (`docs/beep-opening.md` §5.3): the
/// `(t + |zs|) × q_len` map from one row's query padding to its symbols at
/// `positions` (the commitment's coset encoder, `encode_row`) and to its
/// row values at the points `zs` (the samples' positions,
/// `beep::position_powers`). Returns its rank over `F` and its row count:
/// full row rank is the lemma's conclusion.
///
/// # Panics
///
/// On a layout without a mask region, or a position past the codeword.
pub fn sample_padding_rank(layout: &Layout, positions: &[usize], zs: &[F128]) -> (usize, usize) {
    use crate::ligero::commit::encode_row;
    assert!(layout.masks(), "the query padding is a mask region's");
    let (qs, ql, n) = (layout.q_block_start(), layout.q_len(), layout.codeword_len());
    let ntt = morps_ntt::AdditiveNttF128::standard_coset(layout.log_domain);
    let mut rows = vec![vec![F128::ZERO; ql]; positions.len()];
    let mut buf = vec![F128::ZERO; n];
    for p in 0..ql {
        let mut msg = vec![F128::ZERO; layout.msg_len()];
        msg[qs + p] = F128::ONE;
        encode_row(&ntt, &msg, &mut buf);
        for (row, &at) in rows.iter_mut().zip_eq(positions) {
            row[p] = buf[at];
        }
    }
    for &z in zs {
        rows.push(super::beep::position_powers(layout, z)[qs..qs + ql].to_vec());
    }
    (f128_rank(rows.clone()), rows.len())
}

/// Rank over `F` by elimination.
fn f128_rank(mut m: Vec<Vec<F128>>) -> usize {
    let (nr, nc) = (m.len(), m.first().map_or(0, Vec::len));
    let mut rank = 0usize;
    for col in 0..nc {
        let Some(piv) = (rank..nr).find(|&r| !m[r][col].is_zero()) else { continue };
        m.swap(rank, piv);
        let inv = m[rank][col].invert().expect("a nonzero pivot inverts");
        let pivot = m[rank].clone();
        for (r, row) in m.iter_mut().enumerate() {
            if r != rank && !row[col].is_zero() {
                let f = row[col] * inv;
                for (x, &p) in row[col..].iter_mut().zip_eq(&pivot[col..]) {
                    *x += f * p;
                }
            }
        }
        rank += 1;
        if rank == nr {
            break;
        }
    }
    rank
}
