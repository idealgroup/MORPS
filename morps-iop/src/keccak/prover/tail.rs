//! The instance-round tail of a χ layer, after the trit phase: the
//! materialized table with its constant blocks stored once (`ChiTable`,
//! classified by `Groups`), its cycle coordinates (`Cycles`), its quad
//! folds and the lookahead grid on them (`cycle_grid`), the in-place half
//! fold (`fold_half_slack`),
//! the packed/expanded block plumbing (`pack_p`,
//! `expand_packed_block`, `fill_ghosts`), and the dense phase's tables
//! (`DenseCube`), which the witness layer's dense rounds share. The
//! witness layer folds its whole instance axis here (`fold_instances`).

use super::*;
use morps_field::ZipEq;
use std::mem::MaybeUninit;

/// In-place half fold on `buf[..2h]` at r, then re-zero the slack.
pub(crate) fn fold_half_slack(buf: &mut [F128], h: usize, r: F128) {
    {
        let (lo, hi) = buf.split_at_mut(h);
        let hi: &[F128] = &hi[..h];
        // About a nanosecond a pair: the deployed proof's folds (≤ 1,600
        // pairs) run on the calling thread.
        let per = par_chunk(h, 1).min(h);
        lo.par_chunks_mut(per).zip_eq(hi.par_chunks(per)).for_each(|(lo, hi)| morps_field::kernels::fold_halves(lo, hi, r));
    }
    for v in buf[h..h + 128].iter_mut() {
        *v = F128::ZERO;
    }
}

/// A quad of the lookahead: four blocks (the two bound variables'
/// corners `00, 01, 10, 11`, each [`LIVE_CELLS`] cells) and the eq
/// weight of their suffix.
#[derive(Clone, Copy)]
pub(crate) struct Quad<'a> {
    pub(crate) e: F128,
    pub(crate) m: [&'a [F128]; 4],
}

/// A χ layer's weights in cycle coordinates (docs/sumcheck-kernels.md §7.2):
/// for each cycle `c = (y, z)`, the five cells `j = 320y + 64x + z` of one
/// row of χ, the scales `β` that put the row's quadratic part
/// `sum_x P_x a_{x+1} a_{x+2}` on unit edge weights, their inverses, the
/// shifts of `(u, v, r, s)` that absorb its linear part but `μ t`, and the
/// constant `ω` the shifts leave. A block in these coordinates holds
/// `(û, v̂, r̂, ŝ, t)` in the cells of `(a_0, …, a_4)`, and its summand is
/// `ûv̂ + r̂ŝ + t² + μt + ω`. A cycle with a zero weight has no unit
/// scaling: it keeps its cells and its summand is the cells' own.
pub(crate) struct Cycles {
    /// A cycle's weights `P_x` when one is zero, else `None`.
    raw: Vec<Option<[F128; 5]>>,
    /// True when every cycle has all five weights nonzero.
    all_scaled: bool,
    beta: Vec<[F128; 5]>,
    beta_inv: Vec<[F128; 5]>,
    shift: Vec<[F128; 4]>,
    mu: Vec<F128>,
    /// `sum ω` over each packed row's cycles.
    omega: [F128; 5],
}

/// Cycles a packed block holds: five rows of 64.
const CYCLES: usize = LIVE_CELLS / 5;

/// Cycle `c`'s cell `x`.
#[inline(always)]
fn cell_of(c: usize, x: usize) -> usize {
    (c / 64) * 320 + x * 64 + c % 64
}

impl Cycles {
    /// The coordinates of the packed weights `p_packed`.
    pub(crate) fn new(p_packed: &[F128]) -> Self {
        assert_eq!(p_packed.len(), LIVE_CELLS);
        let raw: Vec<Option<[F128; 5]>> = (0..CYCLES)
            .map(|c| {
                let p: [F128; 5] = std::array::from_fn(|x| p_packed[cell_of(c, x)]);
                p.contains(&F128::ZERO).then_some(p)
            })
            .collect();
        // Edge x+1 — x+2 weighs P_x: alpha_i = P_{i-1}.
        let alpha: Vec<[F128; 5]> = (0..CYCLES).map(|c| std::array::from_fn(|i| p_packed[cell_of(c, (i + 4) % 5)])).collect();
        let mut inv: Vec<F128> = alpha.iter().zip_eq(&raw).filter(|(_, r)| r.is_none()).flat_map(|(a, _)| *a).collect();
        morps_field::kernels::invert_all(&mut inv).expect("the weights are nonzero");
        let mut inv = inv.as_chunks::<5>().0.iter();
        let (mut beta, mut beta_inv, mut shift, mut mu) =
            (Vec::with_capacity(CYCLES), Vec::with_capacity(CYCLES), Vec::with_capacity(CYCLES), Vec::with_capacity(CYCLES));
        let mut omega = [F128::ZERO; 5];
        for (c, a) in alpha.iter().enumerate() {
            if raw[c].is_some() {
                beta.push([F128::ONE; 5]);
                beta_inv.push([F128::ONE; 5]);
                shift.push([F128::ZERO; 4]);
                mu.push(F128::ZERO);
                continue;
            }
            let ai: [F128; 5] = *inv.next().expect("a cycle's inverses");
            // beta_i beta_{i+1} = alpha_i around the cycle.
            let mut b = [F128::ZERO; 5];
            let mut bi = [F128::ZERO; 5];
            b[0] = (a[0] * a[2] * a[4] * ai[1] * ai[3]).sqrt();
            bi[0] = (a[1] * a[3] * ai[0] * ai[2] * ai[4]).sqrt();
            for i in 0..4 {
                b[i + 1] = a[i] * bi[i];
                bi[i + 1] = b[i] * ai[i];
            }
            debug_assert_eq!(b[4] * b[0], a[4], "the scales close the cycle");
            // The linear part sum_x P_x (a_x + a_{x+2}) in the scaled
            // variables: coefficient (P_i + P_{i-2}) / beta_i.
            let l: [F128; 5] = std::array::from_fn(|i| (p_packed[cell_of(c, i)] + p_packed[cell_of(c, (i + 3) % 5)]) * bi[i]);
            shift.push([l[0], l[1], l[1] + l[4], l[3]]);
            mu.push(l[0] + l[1] + l[2] + l[3] + l[4]);
            omega[c / 64] += l[0] * l[1] + l[3] * (l[1] + l[4]);
            beta.push(b);
            beta_inv.push(bi);
        }
        let all_scaled = raw.iter().all(Option::is_none);
        Self { raw, all_scaled, beta, beta_inv, shift, mu, omega }
    }

    /// Cycle `c`'s product terms at one point `v` of its five slots: into
    /// `q`, and its `t` into `t` to be squared after the sum.
    #[inline(always)]
    fn products(&self, c: usize, v: &[F128; 5], q: &mut Acc256, t: &mut F128) {
        match &self.raw[c] {
            None => {
                q.mac(v[0], v[1]);
                q.mac(v[2], v[3]);
                *t += v[4];
            }
            Some(p) => (0..5).for_each(|x| q.mac(p[x] * v[(x + 1) % 5], v[(x + 2) % 5])),
        }
    }

    /// Cycle `c`'s linear terms at a corner `v`, but `ω`.
    #[inline(always)]
    fn linear(&self, c: usize, v: &[F128; 5], l: &mut Acc256) {
        match &self.raw[c] {
            None => l.mac(self.mu[c], v[4]),
            Some(p) => (0..5).for_each(|x| l.mac(p[x], v[x] + v[(x + 2) % 5])),
        }
    }

    /// Cycle `c`'s cells at lane `z` of row `y` into the coordinates, in place.
    #[inline(always)]
    fn encode_cycle(&self, row: &mut [F128], c: usize, z: usize) {
        let (be, sh) = (&self.beta[c], &self.shift[c]);
        let b0 = be[0] * row[z];
        let b1 = be[1] * row[64 + z];
        let t = be[2] * row[128 + z];
        let b3 = be[3] * row[192 + z];
        let b4 = be[4] * row[256 + z];
        row[z] = b1 + b4 + sh[0];
        row[64 + z] = b0 + t + sh[1];
        row[128 + z] = b3 + t + sh[2];
        row[192 + z] = t + b4 + sh[3];
        row[256 + z] = t;
    }

    /// Row `y`'s cells (`row[x * 64 + z]`) into the coordinates, in place.
    #[inline]
    fn encode_row(&self, row: &mut [F128], y: usize) {
        debug_assert_eq!(row.len(), 320);
        let base = y * 64;
        if self.all_scaled {
            for z in 0..64 {
                self.encode_cycle(row, base + z, z);
            }
        } else {
            for z in 0..64 {
                let c = base + z;
                if self.raw[c].is_none() {
                    self.encode_cycle(row, c, z);
                }
            }
        }
    }

    /// A block's cells into the coordinates, in place.
    pub(crate) fn encode(&self, block: &mut [F128]) {
        debug_assert_eq!(block.len(), LIVE_CELLS);
        for y in 0..5 {
            self.encode_row(&mut block[y * 320..(y + 1) * 320], y);
        }
    }

    /// A block's cells back from the coordinates.
    pub(crate) fn decode(&self, block: &[F128]) -> Vec<F128> {
        debug_assert_eq!(block.len(), LIVE_CELLS);
        let mut out = block.to_vec();
        for c in (0..CYCLES).filter(|&c| self.raw[c].is_none()) {
            let (bi, sh) = (&self.beta_inv[c], &self.shift[c]);
            let k: [F128; 5] = std::array::from_fn(|x| block[cell_of(c, x)]);
            let t = k[4];
            let b4 = k[3] + sh[3] + t;
            let b = [k[1] + sh[1] + t, k[0] + sh[0] + b4, t, k[2] + sh[2] + t, b4];
            for x in 0..5 {
                out[cell_of(c, x)] = bi[x] * b[x];
            }
        }
        out
    }

    /// The odd round's sums over the two blocks `lo`, `hi` (coordinates):
    /// the summand at `X = 0, 1` and its `X²` coefficient.
    pub(crate) fn line(&self, lo: &[F128], hi: &[F128]) -> [F128; 3] {
        let (mut q, mut lin, mut ts) = ([Acc256::zero(); 3], [Acc256::zero(); 2], [F128::ZERO; 3]);
        for c in 0..CYCLES {
            let k = |m: &[F128], x: usize| m[cell_of(c, x)];
            let at: [[F128; 5]; 2] = [std::array::from_fn(|x| k(lo, x)), std::array::from_fn(|x| k(hi, x))];
            let top: [F128; 5] = std::array::from_fn(|x| at[0][x] + at[1][x]);
            for (p, v) in [at[0], at[1], top].iter().enumerate() {
                self.products(c, v, &mut q[p], &mut ts[p]);
            }
            for (p, v) in at.iter().enumerate() {
                self.linear(c, v, &mut lin[p]);
            }
        }
        let omega = self.omega.iter().fold(F128::ZERO, |s, &o| s + o);
        let q = q.map(Acc256::reduce);
        [q[0] + ts[0].square() + lin[0].reduce() + omega, q[1] + ts[1].square() + lin[1].reduce() + omega, q[2] + ts[2].square()]
    }
}

/// Expand four corner values `(00, 01, 10, 11)` into the `{0, 1, inf}^2` grid.
#[inline(always)]
fn grid_from_corners(a: [F128; 4]) -> [[F128; 3]; 3] {
    let r0 = [a[0], a[1], a[0] + a[1]];
    let r1 = [a[2], a[3], a[2] + a[3]];
    let r2 = [r0[0] + r1[0], r0[1] + r1[1], r0[2] + r1[2]];
    [r0, r1, r2]
}

/// Accumulate `a * b` over one 64-lane coordinate pair into `q`.
#[inline(always)]
fn accum_lane_pair<const SKIP11: bool>(a: [&[F128]; 4], b: [&[F128]; 4], q: &mut [[Acc256; 3]; 3]) {
    for z in 0..64 {
        let ga = grid_from_corners([a[0][z], a[1][z], a[2][z], a[3][z]]);
        let gb = grid_from_corners([b[0][z], b[1][z], b[2][z], b[3][z]]);
        for gx in 0..3 {
            for gy in 0..3 {
                if SKIP11 && gx == 1 && gy == 1 {
                    continue;
                }
                q[gx][gy].mac(ga[gx][gy], gb[gx][gy]);
            }
        }
    }
}

/// Branch-free [`cycle_grid`] for layers where every cycle is scaled.
fn cycle_grid_scaled<const SKIP11: bool>(quads: &[Quad<'_>], cy: &Cycles, ys: core::ops::Range<usize>) -> [[F128; 3]; 3] {
    let corners = if SKIP11 { 3 } else { 4 };
    let omega = cy.omega[ys.clone()].iter().fold(F128::ZERO, |s, &o| s + o);
    let mut grid = [[F128::ZERO; 3]; 3];
    for quad in quads {
        let (mut q, mut t_sum, mut lin) = ([[Acc256::zero(); 3]; 3], [F128::ZERO; 4], [Acc256::zero(); 4]);
        let m = quad.m;
        for y in ys.clone() {
            let row = y * 320;
            // Slice lanes once per row so bounds checks hoist out of the 64-lane loops;
            // process (u, v), (r, s), and t separately to keep live registers small.
            let u = m.map(|b| &b[row..row + 64]);
            let v = m.map(|b| &b[row + 64..row + 128]);
            accum_lane_pair::<SKIP11>(u, v, &mut q);
            let r = m.map(|b| &b[row + 128..row + 192]);
            let s = m.map(|b| &b[row + 192..row + 256]);
            accum_lane_pair::<SKIP11>(r, s, &mut q);
            let t = m.map(|b| &b[row + 256..row + 320]);
            let mu = &cy.mu[y * 64..(y + 1) * 64];
            for (z, &mu_c) in mu.iter().enumerate() {
                for (k, acc) in t_sum.iter_mut().enumerate() {
                    *acc += t[k][z];
                }
                for (k, l) in lin.iter_mut().enumerate().take(corners) {
                    l.mac(mu_c, t[k][z]);
                }
            }
        }
        // XOR linearity lets us expand the 4 corner sums of t once after summing over y and z.
        let ts = grid_from_corners(t_sum);
        let e = quad.e;
        for gx in 0..3 {
            for gy in 0..3 {
                if SKIP11 && gx == 1 && gy == 1 {
                    continue;
                }
                let mut v = q[gx][gy].reduce() + ts[gx][gy].square();
                let k = 2 * gx + gy;
                if gx < 2 && gy < 2 && k < corners {
                    v += lin[k].reduce() + omega;
                }
                grid[gx][gy] += e * v;
            }
        }
    }
    grid
}

/// The lookahead pass over quads of blocks in cycle coordinates
/// ([`Cycles`]), over the packed rows `ys` (of `0..5`): each quad's nine
/// `{0,1,inf}^2` cells of `sum_c (ûv̂ + r̂ŝ + t² + μt + ω)` at its corners and
/// the `X²`/`Y²` coefficients at its ∞ cells, the (1,1) cell left zero when
/// `skip11`, scaled by the quad's eq weight. Two products a cycle a cell,
/// `t²` summed then squared, `μt` at the corners.
pub(crate) fn cycle_grid(quads: &[Quad<'_>], cy: &Cycles, skip11: bool, ys: core::ops::Range<usize>) -> [[F128; 3]; 3] {
    if cy.all_scaled {
        return if skip11 { cycle_grid_scaled::<true>(quads, cy, ys) } else { cycle_grid_scaled::<false>(quads, cy, ys) };
    }
    let corners = if skip11 { 3 } else { 4 };
    let omega = cy.omega[ys.clone()].iter().fold(F128::ZERO, |s, &o| s + o);
    let mut grid = [[F128::ZERO; 3]; 3];
    for quad in quads {
        let (mut q, mut ts, mut lin) = ([[Acc256::zero(); 3]; 3], [[F128::ZERO; 3]; 3], [Acc256::zero(); 4]);
        for c in ys.start * 64..ys.end * 64 {
            // The coordinates at the four corners (member k = 2x + y), then
            // at the nine cells.
            let m: [[F128; 5]; 4] = quad.m.map(|b| std::array::from_fn(|x| b[cell_of(c, x)]));
            let row = |a: [F128; 5], b: [F128; 5]| [a, b, std::array::from_fn(|x| a[x] + b[x])];
            let r0 = row(m[0], m[1]);
            let r1 = row(m[2], m[3]);
            let r2: [[F128; 5]; 3] = std::array::from_fn(|yy| std::array::from_fn(|x| r0[yy][x] + r1[yy][x]));
            for (gx, r) in [r0, r1, r2].iter().enumerate() {
                for (gy, v) in r.iter().enumerate() {
                    if skip11 && gx == 1 && gy == 1 {
                        continue;
                    }
                    cy.products(c, v, &mut q[gx][gy], &mut ts[gx][gy]);
                }
            }
            for (k, l) in lin.iter_mut().enumerate().take(corners) {
                cy.linear(c, &m[k], l);
            }
        }
        let e = quad.e;
        for gx in 0..3 {
            for gy in 0..3 {
                let mut v = q[gx][gy].reduce() + ts[gx][gy].square();
                let k = 2 * gx + gy;
                if gx < 2 && gy < 2 && k < corners {
                    v += lin[k].reduce() + omega;
                }
                grid[gx][gy] += e * v;
            }
        }
    }
    grid
}

/// The lookahead grid in a layer's own coordinates, a cell at a time: the
/// product grid `sum_j P_j L(X,Y,j) R(X,Y,j)` over the nine `{0,1,inf}^2`
/// cells (the (1,1) hole when `skip11`) and the linear corner sums
/// `sum_j P_j (w0 + w2)(corner, j)`, each quad's sums scaled by its eq
/// weight. The reference [`cycle_grid`] is checked against.
#[cfg(test)]
fn chi_grid_quads_scalar(quads: &[Quad<'_>], p_packed: &[F128], skip11: bool) -> ([[F128; 3]; 3], [F128; 4]) {
    chi_grid_quads_rows(quads, p_packed, skip11, 0..5)
}

/// [`chi_grid_quads_scalar`] over the packed rows `ys` only.
#[cfg(test)]
fn chi_grid_quads_rows(quads: &[Quad<'_>], p_packed: &[F128], skip11: bool, ys: core::ops::Range<usize>) -> ([[F128; 3]; 3], [F128; 4]) {
    let corners = if skip11 { 3 } else { 4 };
    let mut grid = [[F128::ZERO; 3]; 3];
    let mut lc = [F128::ZERO; 4];
    for quad in quads {
        // At weight P; the quad's sums are scaled by its eq weight once.
        let (e, m) = (quad.e, quad.m);
        let (mut qgrid, mut qlc) = ([[F128::ZERO; 3]; 3], [F128::ZERO; 4]);
        for y in ys.clone() {
            for xw in 0..5usize {
                let base = y * 320 + xw * 64;
                let (d1, d2) = (VIEW1_OFF[xw], VIEW2_OFF[xw]);
                for z in 0..64usize {
                    let j = base + z;
                    let v1 = (j as isize + d1) as usize;
                    let v2 = (j as isize + d2) as usize;
                    let wq = p_packed[j];
                    let [l00, l01, l10, l11] = [0, 1, 2, 3].map(|k| m[k][v1] * wq);
                    let [r00, r01, r10, r11] = [0, 1, 2, 3].map(|k| m[k][v2]);
                    let (l0i, l1i) = (l00 + l01, l10 + l11);
                    let (r0i, r1i) = (r00 + r01, r10 + r11);
                    let l = [[l00, l01, l0i], [l10, l11, l1i], [l00 + l10, l01 + l11, l0i + l1i]];
                    let r = [[r00, r01, r0i], [r10, r11, r1i], [r00 + r10, r01 + r11, r0i + r1i]];
                    for x in 0..3 {
                        for yy in 0..3 {
                            if !(skip11 && x == 1 && yy == 1) {
                                qgrid[x][yy] += l[x][yy] * r[x][yy];
                            }
                        }
                    }
                    // linear corners: wq * (w0 + w2), w2 = the r view.
                    let rr = [r00, r01, r10, r11];
                    for v in 0..corners {
                        qlc[v] += wq * (m[v][j] + rr[v]);
                    }
                }
            }
        }
        for x in 0..3 {
            for yy in 0..3 {
                grid[x][yy] += e * qgrid[x][yy];
            }
        }
        for v in 0..corners {
            lc[v] += e * qlc[v];
        }
    }
    (grid, lc)
}

/// Per-x-word element offsets of the chi views in the ghost-free packed
/// block (row stride 320 = 5 words): view1 = ((x+1)%5 - x)*64,
/// view2 = ((x+2)%5 - x)*64, so every read stays inside the block.
#[cfg(test)]
const VIEW1_OFF: [isize; 5] = [64, 64, 64, 64, -256];
#[cfg(test)]
const VIEW2_OFF: [isize; 5] = [128, 128, 128, -192, -192];

/// Gather the 4096-cell weight tensor's real cells into the packed
/// 1600-cell layout (lane by lane, [`Lane::packed_cells`]).
pub(crate) fn pack_p(p: &[F128]) -> Vec<F128> {
    let mut out = vec![F128::ZERO; LIVE_CELLS];
    for l in Lane::ALL {
        out[l.packed_cells()].copy_from_slice(&p[l.cells()]);
    }
    out
}

/// Scatter a folded 1600-cell packed block back to the 4096-cell padded
/// layout, the pad words zero. The chi layers then add the ghosts
/// ([`fill_ghosts`]); the witness layer takes it as it is.
pub(crate) fn expand_packed_block(folded: &[F128]) -> Vec<F128> {
    let mut full = vec![F128::ZERO; BLOCK_CELLS];
    for l in Lane::ALL {
        full[l.cells()].copy_from_slice(&folded[l.packed_cells()]);
    }
    full
}

/// Re-populate an expanded block's x = 5, 6 duplicate words from x = 0, 1:
/// the chi layers' dense rounds read their views at word-stride offsets
/// and need them.
pub(crate) fn fill_ghosts(full: &mut [F128]) {
    for l in Lane::ALL.into_iter().filter(|l| l.x() < 2) {
        full.copy_within(l.cells(), cell(l.x() + 5, l.y(), 0));
    }
}

/// The dense phase's tables, folded together: a layer's residual `t` over
/// one expanded block's 4,096 cells `(y·8 + x)·zw + z` and its weight `p`.
/// Each fold binds the top remaining bit of z, then of y, then of x.
pub(crate) struct DenseCube {
    pub(crate) t: Vec<F128>,
    pub(crate) p: Vec<F128>,
    zw: usize,
    yw: usize,
    xw: usize,
}

impl DenseCube {
    pub(crate) fn new(t: Vec<F128>, p: Vec<F128>) -> Self {
        assert_eq!((t.len(), p.len()), (BLOCK_CELLS, BLOCK_CELLS), "one expanded block");
        Self { t, p, zw: 64, yw: 8, xw: 8 }
    }

    /// Visit the live pairs `(lo, hi, step)` of the axis bound next
    /// (`y, x < 5`, ghosts and pads skipped): `hi` is `lo` with that bit
    /// set, `step` the distance between neighbouring `x` cells.
    pub(crate) fn pairs(&self, mut f: impl FnMut(usize, usize, usize)) {
        let (zw, yw, xw) = (self.zw, self.yw, self.xw);
        if zw > 1 {
            for y in 0..5usize {
                for x in 0..5usize {
                    let row = (y * 8 + x) * zw;
                    for z in 0..zw / 2 {
                        f(row + z, row + z + zw / 2, zw);
                    }
                }
            }
        } else if yw > 1 {
            for y in 0..(yw / 2).min(5) {
                for x in 0..5usize {
                    f(y * 8 + x, (y + yw / 2) * 8 + x, 1);
                }
            }
        } else {
            for x in 0..xw / 2 {
                f(x, x + xw / 2, 1);
            }
        }
    }

    /// Fold the next axis' top bit at `r`, every row (ghosts included;
    /// pads stay zero).
    pub(crate) fn fold(&mut self, r: F128) {
        let Self { t, p, zw, yw, xw } = self;
        let mut fold = |to: usize, lo: usize, hi: usize| {
            for v in [&mut *t, &mut *p] {
                let (a, b) = (v[lo], v[hi]);
                v[to] = a + r * (a + b);
            }
        };
        if *zw > 1 {
            let hz = *zw / 2;
            for row in 0..64usize {
                for z in 0..hz {
                    fold(row * hz + z, row * *zw + z, row * *zw + z + hz);
                }
            }
            *zw = hz;
        } else if *yw > 1 {
            let hy = *yw / 2;
            for y in 0..hy {
                for x in 0..8usize {
                    fold(y * 8 + x, y * 8 + x, (y + hy) * 8 + x);
                }
            }
            *yw = hy;
        } else {
            assert!(*xw > 1, "every cell variable bound");
            let hx = *xw / 2;
            for x in 0..hx {
                fold(x, x, x + hx);
            }
            *xw = hx;
        }
    }

    /// Whether `y` is bound: the χ layers stop here, at five `x` slices.
    pub(crate) fn y_bound(&self) -> bool {
        self.zw == 1 && self.yw == 1
    }
}

/// `x̃(rs, ·)` over the packed block: every instance variable of the bit
/// table folded at `rs` (binding order, top instance bit first) — the
/// witness layer's residual once its instance rounds are bound. Each run
/// of 64 consecutive instances (fewer below `2^6`) is folded over its low
/// six bits by [`Materialize`], times `eq(rs_hi, run)`, into a 1,600-cell
/// accumulator per rayon task; an all-zero run is skipped.
pub(crate) fn fold_instances(bits: &[u64], nu: usize, rs: &[F128]) -> Vec<F128> {
    assert_eq!(rs.len(), nu, "one challenge an instance variable");
    assert_eq!(bits.len(), PACKED_BLOCK_WORDS << nu);
    let lo = nu.min(6);
    let m = Materialize::new(nu, lo, &rs[nu - lo..]);
    let eq_hi = eq_table(&coords_from_bound(&rs[..nu - lo]));
    let runs = eq_hi.len();
    // A run's 64 blocks materialize in about 6 µs and add into the
    // accumulator in about 2.
    let per = par_chunk(runs, 8_000);
    (0..runs.div_ceil(per))
        .into_par_iter()
        .map(|c| {
            let mut sc = m.scratch();
            let mut chunk = vec![MaybeUninit::new(F128::ZERO); LIVE_CELLS];
            let mut acc: Vec<Acc256> = (0..LIVE_CELLS).map(|_| Acc256::zero()).collect();
            for run in c * per..((c + 1) * per).min(runs) {
                if bits[(run << lo) * PACKED_BLOCK_WORDS..((run + 1) << lo) * PACKED_BLOCK_WORDS].iter().all(|&w| w == 0) {
                    continue;
                }
                m.block(bits, |l| (run << lo) | l, &mut sc, &mut chunk, None);
                let e = eq_hi[run];
                for (a, x) in acc.iter_mut().zip_eq(&chunk) {
                    // Safety: initialised at allocation, and every cell
                    // rewritten by `block`.
                    a.mac(e, unsafe { x.assume_init() });
                }
            }
            acc.into_iter().map(Acc256::reduce).collect::<Vec<F128>>()
        })
        .reduce(
            || vec![F128::ZERO; LIVE_CELLS],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip_eq(b) {
                    *x += y;
                }
                a
            },
        )
}

/// The eq(rs) byte LUTs over the folded (`h_pre`) axis and the shape, built
/// once a layer. [`Materialize::block`] folds one group of `2^ell` rows — a
/// χ table's suffix block over its top bits, or a run of the witness's
/// consecutive instances over their low bits ([`fold_instances`]).
struct Materialize {
    hpre: usize,
    col_words: usize,
    nb: usize,
    luts: Vec<[F128; 256]>,
}

/// One rayon task's staging for [`Materialize::block`].
type MaterializeScratch = (Vec<[u64; 64]>, Vec<u64>);

impl Materialize {
    fn new(nu: usize, ell: usize, rs: &[F128]) -> Self {
        assert!(ell <= 6 + 8, "eq LUT layout supports ell <= 14");
        assert!(ell <= nu, "the folded axis is the table's");
        let hpre = 1usize << ell;
        // Indexed by h_pre, the top ell instance bits; `rs` is in binding
        // order (top bit first), so its coordinates are the reverse.
        let eqr = eq_table(&coords_from_bound(rs));
        // Byte LUTs over the h_pre axis: nb byte positions per column word
        // group of 64 h_pre values.
        let col_words = hpre.div_ceil(64);
        let nb = hpre.div_ceil(8);
        let luts = morps_field::f2map::byte_tables(&eqr[..hpre]);
        Self { hpre, col_words, nb, luts }
    }

    // Line-blocked staging: the h_pre gather stride is a power of two
    // times the block size, so per-word gathers map every load to the
    // same L1 set and re-fetch each 64 B row line 8 times across the
    // w-loop (fold_bits documents the same failure). Stage each row line
    // once per (b, y); build columns from the stage. One staging set per
    // rayon task.
    fn scratch(&self) -> MaterializeScratch {
        (vec![[0u64; 64]; self.col_words], vec![0u64; self.hpre.max(64) * 5])
    }

    /// The suffix group whose row `hp` is block `row(hp)` folded into
    /// `chunk` (one packed block, every cell written), optionally encoded
    /// into cycle coordinates row-by-row while each 5 KiB row is hot in L1.
    fn block(
        &self,
        bits: &[u64],
        row: impl Fn(usize) -> usize,
        (cols, st8): &mut MaterializeScratch,
        chunk: &mut [MaybeUninit<F128>],
        cycles: Option<&Cycles>,
    ) {
        use morps_core::mle::transpose64;
        let (hpre, col_words, nb, luts) = (self.hpre, self.col_words, self.nb, &self.luts);
        for y in 0..5usize {
            for hp in 0..hpre {
                let src = row(hp) * PACKED_BLOCK_WORDS + y * 5;
                st8[hp * 5..hp * 5 + 5].copy_from_slice(&bits[src..src + 5]);
            }
            // Ghost-free output: 5 real lanes per row at
            // stride 320; the chi views wrap via
            // VIEW1_OFF / VIEW2_OFF at read time.
            let row = y * 320;
            for w in 0..5usize {
                for (cw, col) in cols.iter_mut().enumerate() {
                    for (hp, c) in col.iter_mut().enumerate() {
                        let hpg = cw * 64 + hp;
                        *c = if hpg < hpre { st8[hpg * 5 + w] } else { 0 };
                    }
                    transpose64(col);
                }
                let dst = row + w * 64;
                if col_words == 1 && nb == 8 {
                    // ell = 6 fast path: branch-free EOR3.
                    for z in 0..64usize {
                        chunk[dst + z].write(reduce_word(cols[0][z], luts, 0));
                    }
                } else {
                    for z in 0..64usize {
                        let mut acc = F128::ZERO;
                        for (cw, col) in cols.iter().enumerate().take(col_words) {
                            let column = col[z];
                            let base = cw * 8;
                            if base + 8 <= nb {
                                acc += reduce_word(column, luts, base);
                            } else {
                                for byte in 0..nb - base {
                                    let idx = ((column >> (byte * 8)) & 0xff) as usize;
                                    if idx != 0 {
                                        acc += luts[base + byte][idx];
                                    }
                                }
                            }
                        }
                        chunk[dst + z].write(acc);
                    }
                }
            }
            if let Some(cy) = cycles {
                // SAFETY: the five lane loops above wrote every element of `chunk[row..row + 320]`.
                let row_init = unsafe { std::slice::from_raw_parts_mut(chunk[row..row + 320].as_mut_ptr().cast::<F128>(), 320) };
                cy.encode_row(row_init, y);
            }
        }
    }
}

// ------------------------------------------- the χ table, constants once

/// Where a block of a χ layer's instance-folded table keeps its cells
/// ([`ChiTable`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Slot {
    /// A constant block, stored once: template `t`, every block a
    /// constant group or quad of that template folded to.
    Const(u32),
    /// The block's own cells: block `i` of the own store.
    Own(u32),
}

/// A χ layer table's trit groups, classified, and where each group's
/// blocks sit in the table's words.
///
/// The χ tables hold their instances bit-reversed
/// ([`crate::keccak::layout::chi_position`]), so suffix group `b` is `2^ell`
/// consecutive instances, row `hp` being instance `rev_ell(hp)`. A group
/// whose blocks are all one state is **constant**: its binary trit leaves
/// are that state's, its ∞ leaves zero, its materialized block the state's
/// bits, and a quad of constant blocks of one state folds to that block.
///
/// A whole table ([`ChiBits::Whole`]) is classified off its words
/// ([`Groups::scan`]), group `b`'s rows at stride `2^(nu − ell)`; a stepped
/// table ([`ChiBits::Grouped`]) holds only its own groups' rows, one group
/// after another, and the templates beside them.
pub(crate) struct Groups {
    pub(crate) nu: usize,
    pub(crate) ell: usize,
    /// One slot a suffix group, in suffix order.
    pub(crate) slots: Vec<Slot>,
    /// The packed blocks of the constant groups' states, `Slot::Const(t)`'s.
    pub(crate) templates: Vec<[u64; PACKED_BLOCK_WORDS]>,
    /// The own groups, `Slot::Own(i)` is `own[i]`, in suffix order.
    pub(crate) own: Vec<OwnGroup>,
    /// Blocks between a group's consecutive rows in the table's words.
    pub(crate) stride: usize,
}

/// An own group of a χ table: its suffix and where its row `0` sits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OwnGroup {
    pub(crate) suffix: usize,
    pub(crate) first: usize,
}

impl Groups {
    /// Classify a whole χ table's groups at depth `ell`. At `ell = 0` a
    /// group is one block and nothing is constant.
    pub(crate) fn scan(bits: &[u64], nu: usize, ell: usize) -> Self {
        let (hpre, bsuf) = (1usize << ell, 1usize << (nu - ell));
        let block = |h: usize| -> &[u64; PACKED_BLOCK_WORDS] { bits[h * PACKED_BLOCK_WORDS..(h + 1) * PACKED_BLOCK_WORDS].try_into().expect("a block") };
        let constant: Vec<bool> = if ell == 0 {
            vec![false; bsuf]
        } else {
            (0..bsuf).into_par_iter().map(|b| (1..hpre).all(|hp| block((hp << (nu - ell)) | b) == block(b))).collect()
        };
        let mut g = Classify::new(nu, ell, bsuf);
        for (b, c) in constant.into_iter().enumerate() {
            if c {
                g.constant(b, *block(b), |&k| k);
            } else {
                g.own(b, b);
            }
        }
        g.done(bsuf)
    }

    /// Every group its own: the plain fold.
    #[cfg(test)]
    pub(crate) fn every_group_own(nu: usize, ell: usize) -> Self {
        let bsuf = 1usize << (nu - ell);
        let mut g = Classify::<[u64; PACKED_BLOCK_WORDS]>::new(nu, ell, bsuf);
        for b in 0..bsuf {
            g.own(b, b);
        }
        g.done(bsuf)
    }

    /// Block `hp` of own group `o` in the table's words.
    #[inline]
    pub(crate) fn row(&self, o: OwnGroup, hp: usize) -> usize {
        o.first + hp * self.stride
    }
}

/// [`Groups`] built group by group in suffix order: constant groups
/// deduplicated by a key (a packed block, or a state), own groups placed.
pub(crate) struct Classify<K> {
    groups: Groups,
    index: std::collections::HashMap<K, u32>,
    keys: Vec<K>,
}

impl<K: Eq + std::hash::Hash + Clone> Classify<K> {
    pub(crate) fn new(nu: usize, ell: usize, bsuf: usize) -> Self {
        let groups = Groups { nu, ell, slots: Vec::with_capacity(bsuf), templates: Vec::new(), own: Vec::new(), stride: 0 };
        Self { groups, index: std::collections::HashMap::new(), keys: Vec::new() }
    }

    /// Suffix `b` (the next) is constant at `key`; `block` packs a new
    /// key's template.
    pub(crate) fn constant(&mut self, b: usize, key: K, block: impl Fn(&K) -> [u64; PACKED_BLOCK_WORDS]) {
        debug_assert_eq!(self.groups.slots.len(), b);
        let next = self.keys.len() as u32;
        let t = *self.index.entry(key.clone()).or_insert(next);
        if t == next {
            self.groups.templates.push(block(&key));
            self.keys.push(key);
        }
        self.groups.slots.push(Slot::Const(t));
    }

    /// Suffix `b` (the next) is its own, its row `0` at block `first`.
    pub(crate) fn own(&mut self, b: usize, first: usize) {
        debug_assert_eq!(self.groups.slots.len(), b);
        self.groups.slots.push(Slot::Own(self.groups.own.len() as u32));
        self.groups.own.push(OwnGroup { suffix: b, first });
    }

    /// The groups, rows `stride` blocks apart, and the templates' keys.
    pub(crate) fn finish(mut self, stride: usize) -> (Groups, Vec<K>) {
        self.groups.stride = stride;
        (self.groups, self.keys)
    }

    fn done(self, bsuf: usize) -> Groups {
        self.finish(bsuf).0
    }
}

/// **A χ layer table as a chain hands it to a layer.**
pub enum ChiBits<'a> {
    /// The whole table, `2^nu` packed blocks in the χ order (block `h` at
    /// [`crate::keccak::layout::chi_position`]`(h, nu)`).
    Whole(&'a [u64]),
    /// Only the own groups' blocks, with their classification
    /// ([`crate::keccak::chain::Stepped`]).
    Grouped(Grouped<'a>),
}

/// The own groups' packed blocks, one group's `2^ell` rows after another,
/// and the `Groups` they are; and, when the chain steps its tables, the
/// next layer's step, which the trit phase runs group by group
/// ([`InverseStep`]).
pub struct Grouped<'a> {
    pub(crate) bits: &'a [u64],
    pub(crate) groups: &'a Groups,
    pub(crate) step: Option<InverseStep<'a>>,
}

/// **The next layer's table, stepped inside this layer's trit phase.** The
/// own groups' live states `A_j` (one group's `2^ell` rows after another,
/// as the table's rows), each taken one inverse round back to `A_{j−1}`
/// ([`crate::keccak::inverse::inv_round_m`] at round constant `rc`) and the state it
/// passes through, `m(A_{j−1})`, packed into `next` at the same row. The
/// trit phase walks the groups as tasks already, so each task steps its own
/// group's states: the stepping is no parallel region of its own
/// ([`crate::keccak::chain::Stepped`]). `done` is set once every group is stepped.
pub struct InverseStep<'a> {
    pub(crate) states: &'a mut [crate::keccak::State],
    /// Each state's round constants' mask: all ones, or zero for an
    /// instance whose constants are scaled by zero
    /// ([`crate::keccak::live::Live`]).
    pub(crate) masks: &'a [u64],
    pub(crate) next: &'a mut [u64],
    pub(crate) rc: u64,
    pub(crate) it: &'a crate::keccak::inverse::InvTheta,
    pub(crate) done: &'a mut bool,
}

impl InverseStep<'_> {
    /// One group's rows: each state stepped back in place, its `m` packed
    /// into the group's rows of the next table.
    pub(crate) fn group(rc: u64, it: &crate::keccak::inverse::InvTheta, states: &mut [crate::keccak::State], masks: &[u64], next: &mut [u64]) {
        let (rows, rest) = next.as_chunks_mut::<PACKED_BLOCK_WORDS>();
        debug_assert!(rest.is_empty(), "whole rows");
        for ((st, mask), dst) in states.iter_mut().zip_eq(masks).zip_eq(rows) {
            let (a, m) = crate::keccak::inverse::inv_round_m(st, rc & mask, it);
            *st = a;
            *dst = *m.lanes();
        }
    }
}

impl ChiBits<'_> {
    /// The whole table in the χ order — for a test or a measurement.
    #[cfg(any(test, feature = "testing"))]
    pub fn to_whole(&self, nu: usize, ell: usize) -> Vec<u64> {
        match self {
            ChiBits::Whole(w) => w.to_vec(),
            ChiBits::Grouped(Grouped { bits, groups, .. }) => {
                assert_eq!((groups.nu, groups.ell), (nu, ell), "the table's shape");
                let mut out = vec![0u64; (1usize << nu) * PACKED_BLOCK_WORDS];
                for (b, slot) in groups.slots.iter().enumerate() {
                    for hp in 0..1usize << ell {
                        let src: &[u64] = match *slot {
                            Slot::Const(t) => &groups.templates[t as usize],
                            Slot::Own(i) => {
                                let r = groups.row(groups.own[i as usize], hp) * PACKED_BLOCK_WORDS;
                                &bits[r..r + PACKED_BLOCK_WORDS]
                            }
                        };
                        let d = ((hp << (nu - ell)) | b) * PACKED_BLOCK_WORDS;
                        out[d..d + PACKED_BLOCK_WORDS].copy_from_slice(src);
                    }
                }
                out
            }
        }
    }
}

/// A χ layer's table after the trit phase: one packed block (1,600 cells)
/// per remaining instance suffix, each its own or a constant template
/// stored once (`Slot`). A quad of four constant blocks of one template
/// is read as the template's grid times the quad's eq mass and folds to
/// the template without touching a cell; other quads are computed in place
/// of one of their own blocks. Reused across a chain's layers.
#[derive(Default)]
pub struct ChiTable {
    slots: Vec<Slot>,
    own: Vec<F128>,
    consts: Vec<F128>,
    next_slots: Vec<Slot>,
    /// The last two blocks, side by side, for the odd trailing round.
    pair: Vec<F128>,
    /// The layer's byte tables of `P` over the lanes ([`Lane::word`]),
    /// refilled in place each layer ([`ByteTables::fill`]).
    pub(crate) pluts: ByteTables,
    /// The trit phase's tables, one set a run ([`super::trit::TritAcc`]).
    pub(crate) trit: Vec<super::trit::TritAcc>,
}

impl ChiTable {
    fn block(&self, s: Slot) -> &[F128] {
        let (store, i) = match s {
            Slot::Const(t) => (&self.consts, t as usize),
            Slot::Own(i) => (&self.own, i as usize),
        };
        &store[i * LIVE_CELLS..(i + 1) * LIVE_CELLS]
    }

    /// Blocks remaining.
    #[cfg(test)]
    pub(crate) fn blocks(&self) -> usize {
        self.slots.len()
    }

    /// Cells resident in the two stores — what the collapse saves against
    /// `blocks() · 1,600`.
    #[cfg(test)]
    pub(crate) fn resident_cells(&self) -> usize {
        self.own.len() + self.consts.len()
    }

    /// Fold the first `ell` instance variables out of `bits` at `rs`
    /// ([`Materialize`]), computing only `groups`' own groups: a
    /// constant group's block is its state's bits, one template a state.
    /// When `cycles` is `Some`, each row is encoded into cycle coordinates
    /// ([`Cycles::encode`]) as soon as it is materialized, and templates
    /// are encoded in place.
    pub(crate) fn materialize(&mut self, bits: &[u64], nu: usize, ell: usize, rs: &[F128], groups: &Groups, cycles: Option<&Cycles>) {
        let m = Materialize::new(nu, ell, rs);
        self.slots.clear();
        self.slots.extend_from_slice(&groups.slots);
        self.consts.clear();
        for t in &groups.templates {
            self.consts.extend(template_cells(t));
        }
        if let Some(cy) = cycles {
            self.consts.chunks_mut(LIVE_CELLS).for_each(|b| cy.encode(b));
        }
        let total = groups.own.len() * LIVE_CELLS;
        self.own.clear();
        self.own.reserve(total);
        // About 5.5 µs an own group of 64 blocks, 13.5 µs with cycle encoding.
        let item_ns = if cycles.is_some() { 13_500 } else { 5_500 };
        let per = par_chunk(groups.own.len(), item_ns);
        self.own.spare_capacity_mut()[..total]
            .par_chunks_mut(LIVE_CELLS)
            .zip_eq(&groups.own)
            .with_min_len(per)
            .for_each_init(|| m.scratch(), |sc, (chunk, &o)| m.block(bits, |hp| groups.row(o, hp), sc, chunk, cycles));
        // Safety: every element of own[..total] was written above.
        unsafe { self.own.set_len(total) };
    }

    /// Each template's lookahead term: the summand of a quad of four copies
    /// at eq weight one, the same at its four corners (its ∞ cells are
    /// zero).
    pub(crate) fn template_terms(&self, cy: &Cycles) -> Vec<F128> {
        (0..self.consts.len() / LIVE_CELLS)
            .map(|t| {
                let d = self.block(Slot::Const(t as u32));
                let g = cycle_grid(&[Quad { e: F128::ONE, m: [d; 4] }], cy, false, 0..5);
                debug_assert!(g[2].iter().chain(&[g[0][2], g[1][2]]).all(|&v| v == F128::ZERO), "a constant quad's ∞ cells");
                g[0][0]
            })
            .collect()
    }

    /// One lookahead pass over the quads `(b, b + q, b + 2q, b + 3q)`: the
    /// grid of the summand ([`cycle_grid`]) at eq weights `eq_suf[b]`, a
    /// constant quad read off `terms` ([`template_terms`](Self::template_terms)).
    pub(crate) fn grid(&self, eq_suf: &[F128], cy: &Cycles, terms: &[F128], skip11: bool) -> [[F128; 3]; 3] {
        let nq = self.slots.len() / 4;
        let mut mass = vec![F128::ZERO; terms.len()];
        let mut quads = Vec::with_capacity(nq);
        for (b, &e) in eq_suf[..nq].iter().enumerate() {
            match self.quad(b, nq) {
                QuadSlots::Const(t) => mass[t as usize] += e,
                QuadSlots::Mixed(m) => quads.push(Quad { e, m: m.map(|s| self.block(s)) }),
            }
        }
        let zero = || [[F128::ZERO; 3]; 3];
        // About 10 µs a quad (2 µs a packed row). Split quads into rows only
        // when tasks actually split a quad across threads, avoiding redundant
        // per-quad reductions and squares otherwise.
        let per_quad = par_chunk(quads.len(), 10_000);
        let per_row = par_chunk(5usize.saturating_mul(quads.len()), 2_000);
        let mut grid = if !morps_field::par::worth(quads.len().saturating_mul(10_000)) {
            cycle_grid(&quads, cy, skip11, 0..5)
        } else if quads.len() < 2 * rayon::current_num_threads() && per_row < 5 {
            (0..5usize.saturating_mul(quads.len()))
                .into_par_iter()
                .with_min_len(per_row)
                .map(|t| cycle_grid(&quads[t / 5..t / 5 + 1], cy, skip11, t % 5..t % 5 + 1))
                .reduce(zero, add_grid)
        } else {
            quads.par_chunks(per_quad.max(1)).map(|c| cycle_grid(c, cy, skip11, 0..5)).reduce(zero, add_grid)
        };
        for (m, &g) in mass.iter().zip_eq(terms) {
            if *m == F128::ZERO {
                continue;
            }
            let g = *m * g;
            grid[0][0] += g;
            grid[0][1] += g;
            grid[1][0] += g;
            if !skip11 {
                grid[1][1] += g;
            }
        }
        grid
    }

    fn quad(&self, b: usize, nq: usize) -> QuadSlots {
        let m = [self.slots[b], self.slots[b + nq], self.slots[b + 2 * nq], self.slots[b + 3 * nq]];
        match m {
            [Slot::Const(t), ..] if m.iter().all(|&s| s == m[0]) => QuadSlots::Const(t),
            _ => QuadSlots::Mixed(m),
        }
    }

    /// Bind the quads' two variables at `(rx, ry)`: a constant quad stays its
    /// template; every other is computed in place of its first own block, or,
    /// for a quad of constants of two templates, into a block appended to the
    /// own store. The other own blocks are dead until the next materialize.
    pub(crate) fn fold_quads(&mut self, rx: F128, ry: F128) {
        let nq = self.slots.len() / 4;
        self.next_slots.clear();
        let mut work: Vec<([Slot; 4], u32)> = Vec::new();
        let mut blocks = (self.own.len() / LIVE_CELLS) as u32;
        for b in 0..nq {
            let s = match self.quad(b, nq) {
                QuadSlots::Const(t) => Slot::Const(t),
                QuadSlots::Mixed(m) => {
                    let into = m.iter().find_map(|s| match *s {
                        Slot::Own(i) => Some(i),
                        Slot::Const(_) => None,
                    });
                    let into = into.unwrap_or_else(|| {
                        blocks += 1;
                        blocks - 1
                    });
                    work.push((m, into));
                    Slot::Own(into)
                }
            };
            self.next_slots.push(s);
        }
        self.own.resize(blocks as usize * LIVE_CELLS, F128::ZERO);
        // Hand each quad its target block mutably and its other members
        // shared: own blocks are taken out of the store once each.
        let mut store: Vec<Option<&mut [F128]>> = self.own.chunks_mut(LIVE_CELLS).map(Some).collect();
        let consts = &self.consts;
        let jobs: Vec<(&mut [F128], [Member<'_>; 4])> = work
            .iter()
            .map(|&(m, into)| {
                let out = store[into as usize].take().expect("each own block is one quad's");
                let members = m.map(|s| match s {
                    Slot::Own(i) if i == into => Member::Out,
                    Slot::Own(i) => Member::In(store[i as usize].take().expect("each own block is one quad's")),
                    Slot::Const(t) => Member::In(&consts[t as usize * LIVE_CELLS..(t as usize + 1) * LIVE_CELLS]),
                });
                (out, members)
            })
            .collect();
        // About 4 µs a quad: the deployed proof's handful run on the calling
        // thread.
        let per = par_chunk(jobs.len(), 4_000);
        jobs.into_par_iter().with_min_len(per).for_each(|(out, m)| fold_quad_into(out, m, rx, ry));
        std::mem::swap(&mut self.slots, &mut self.next_slots);
    }

    /// The two remaining blocks side by side, then 128 zero cells of view
    /// slack: the odd trailing round's table ([`fold_half_slack`]).
    pub(crate) fn pair(&mut self) -> &mut Vec<F128> {
        assert_eq!(self.slots.len(), 2, "the odd round's two blocks");
        let mut pair = std::mem::take(&mut self.pair);
        pair.clear();
        pair.extend_from_slice(self.block(self.slots[0]));
        pair.extend_from_slice(self.block(self.slots[1]));
        pair.extend(std::iter::repeat_n(F128::ZERO, 128));
        self.pair = pair;
        &mut self.pair
    }

    /// The one remaining block.
    pub(crate) fn last(&self) -> &[F128] {
        assert_eq!(self.slots.len(), 1, "one block left");
        self.block(self.slots[0])
    }
}

/// A quad's four slots: one template four times, or anything else.
enum QuadSlots {
    Const(u32),
    Mixed([Slot; 4]),
}

/// A constant group's materialized block: its state's bits as field
/// elements, packed cell `64·l + z` bit `z` of lane `l`.
fn template_cells(words: &[u64; PACKED_BLOCK_WORDS]) -> impl Iterator<Item = F128> + '_ {
    let bits = morps_core::bits::Bits::view(words, LIVE_CELLS);
    (0..LIVE_CELLS).map(move |c| if bits.get(c) { F128::ONE } else { F128::ZERO })
}

/// A member of a quad being folded ([`ChiTable::fold_quads`]): the block
/// the fold writes, read in place, or another block.
#[derive(Clone, Copy)]
enum Member<'a> {
    Out,
    In(&'a [F128]),
}

/// One quad's quarter fold into `out`, cell by cell: each cell reads its
/// four members before it is written, so a member may be `out` itself.
fn fold_quad_into(out: &mut [F128], m: [Member<'_>; 4], rx: F128, ry: F128) {
    debug_assert_eq!(out.len(), LIVE_CELLS);
    let po = out.as_mut_ptr();
    let p = m.map(|x| match x {
        Member::Out => po as *const F128,
        Member::In(b) => {
            debug_assert_eq!(b.len(), LIVE_CELLS);
            b.as_ptr()
        }
    });
    // Safety: every pointer spans LIVE_CELLS cells; `out` is written
    // only at `j`, after the four reads at `j`, and no `In` block aliases
    // it (own blocks are one quad's, templates are another store).
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    unsafe {
        use morps_field::neon;
        use std::arch::aarch64::*;
        // Products by the two fixed challenges ([`neon::MulBy`]), two
        // cells an iteration so their chains overlap.
        let p = p.map(|q| q as *const u64);
        let po = po as *mut u64;
        let (mx, my) = (neon::MulBy::new(rx), neon::MulBy::new(ry));
        let cell = |j: usize| {
            let [t00, t01, t10, t11] = p.map(|q| vld1q_u64(q.add(2 * j)));
            let u0 = veorq_u64(t00, mx.mul(veorq_u64(t00, t10)));
            let u1 = veorq_u64(t01, mx.mul(veorq_u64(t01, t11)));
            veorq_u64(u0, my.mul(veorq_u64(u0, u1)))
        };
        const _: () = assert!(LIVE_CELLS.is_multiple_of(2));
        for j in (0..LIVE_CELLS).step_by(2) {
            let (a, b) = (cell(j), cell(j + 1));
            vst1q_u64(po.add(2 * j), a);
            vst1q_u64(po.add(2 * j + 2), b);
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
    unsafe {
        if morps_field::cmul::SOFTWARE {
            // Two constants over the block: their tables.
            let (tx, ty) = (morps_field::cmul::MulBy::new(rx), morps_field::cmul::MulBy::new(ry));
            for j in 0..LIVE_CELLS {
                let [t00, t01, t10, t11] = p.map(|q| *q.add(j));
                let u0 = t00 + tx.mul(t00 + t10);
                let u1 = t01 + tx.mul(t01 + t11);
                *po.add(j) = u0 + ty.mul(u0 + u1);
            }
            return;
        }
        for j in 0..LIVE_CELLS {
            let [t00, t01, t10, t11] = p.map(|q| *q.add(j));
            let u0 = t00 + rx * (t00 + t10);
            let u1 = t01 + rx * (t01 + t11);
            *po.add(j) = u0 + ry * (u0 + u1);
        }
    }
}

fn add_grid(mut g: [[F128; 3]; 3], g2: [[F128; 3]; 3]) -> [[F128; 3]; 3] {
    for x in 0..3 {
        for y in 0..3 {
            g[x][y] += g2[x][y];
        }
    }
    g
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The grid in cycle coordinates is the grid in the layer's own cells
    /// with its linear corners added, over three quads, with and without
    /// the (1,1) skip; the odd round's sums likewise; and decoding undoes
    /// encoding.
    #[test]
    fn cycle_grid_matches_cells() {
        let p_packed = morps_core::testing::rand_point_hi_first(13, LIVE_CELLS);
        cycle_grid_matches_cells_at(&p_packed);
    }

    /// The same with zero weights, as a layer whose claims read some lanes
    /// has: rows `y ≥ 3` zero, and one cell of each cycle of row 0.
    #[test]
    fn cycle_grid_matches_cells_with_zero_weights() {
        let mut p_packed = morps_core::testing::rand_point_hi_first(13, LIVE_CELLS);
        p_packed[3 * 320..].fill(F128::ZERO);
        p_packed[4 * 64..5 * 64].fill(F128::ZERO);
        cycle_grid_matches_cells_at(&p_packed);
    }

    fn cycle_grid_matches_cells_at(p_packed: &[F128]) {
        let q = 3 * LIVE_CELLS;
        let folded = morps_core::testing::rand_point_hi_first(7, 4 * q);
        let eq_suf = morps_core::testing::rand_point_hi_first(11, q / LIVE_CELLS);
        let cy = Cycles::new(p_packed);
        let mut coded = folded.clone();
        coded.chunks_mut(LIVE_CELLS).for_each(|b| cy.encode(b));
        let block = |v: &'_ [F128], k: usize| v[k * LIVE_CELLS..(k + 1) * LIVE_CELLS].to_vec();
        for k in 0..12 {
            assert_eq!(cy.decode(&block(&coded, k)), block(&folded, k), "decode undoes encode");
        }
        fn quads<'a>(v: &'a [F128], eq_suf: &[F128]) -> Vec<Quad<'a>> {
            (0..3).map(|b| Quad { e: eq_suf[b], m: [0, 1, 2, 3].map(|k| &v[(b + 3 * k) * LIVE_CELLS..(b + 3 * k + 1) * LIVE_CELLS]) }).collect()
        }
        for skip11 in [false, true] {
            let (mut want, lc) = chi_grid_quads_scalar(&quads(&folded, &eq_suf), p_packed, skip11);
            want[0][0] += lc[0];
            want[0][1] += lc[1];
            want[1][0] += lc[2];
            want[1][1] += lc[3];
            assert_eq!(cycle_grid(&quads(&coded, &eq_suf), &cy, skip11, 0..5), want, "skip11={skip11}");
            assert_ne!(want[0][0], F128::ZERO, "a nontrivial grid");
        }
        // The odd round: the summand at X = 0, 1 and its X² coefficient.
        let (lo, hi) = (&folded[..LIVE_CELLS], &folded[LIVE_CELLS..2 * LIVE_CELLS]);
        let (g, lc) = chi_grid_quads_scalar(&[Quad { e: F128::ONE, m: [lo, lo, hi, hi] }], p_packed, false);
        let line = cy.line(&coded[..LIVE_CELLS], &coded[LIVE_CELLS..2 * LIVE_CELLS]);
        assert_eq!(line, [g[0][0] + lc[0], g[1][0] + lc[2], g[2][0]]);
    }
}
