//! The instance-round tail of a χ layer, after the trit phase: the
//! materialized table with its constant blocks stored once (`ChiTable`,
//! classified by `Groups`), its quad folds and the fused chi lookahead
//! grid (`chi_grid_quads`), the in-place half fold (`fold_half_slack`),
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

/// Fused chi-grid pass over the quads' real cells: the product grid
/// sum_j wq(j) L(X,Y,j) R(X,Y,j) (the nine {0,1,inf}^2 cells, the (1,1)
/// hole under sigma-recovery when `skip11`) and the linear corner sums
/// sum_j wq(j) (w0 + w2)(corner, j) in one pass. The ghost/pad lanes
/// x >= 5 are skipped (their weights are zero). The chi views wrap inside
/// a block (VIEW1_OFF / VIEW2_OFF). The weight kron(eq_suf, P) is never
/// materialized: every sum is linear in the weight, so a quad runs at
/// weight P and its thirteen reduced sums are scaled by its eq weight
/// once.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
pub(crate) fn chi_grid_quads(quads: &[Quad<'_>], p_packed: &[F128], skip11: bool) -> ([[F128; 3]; 3], [F128; 4]) {
    use morps_field::neon;
    use std::arch::aarch64::*;
    debug_assert_eq!(p_packed.len(), LIVE_CELLS);
    let corners = if skip11 { 3 } else { 4 };
    let pw = p_packed.as_ptr() as *const u8;
    unsafe {
        let ld = |p: *const u8, i: usize| vld1q_u8(p.add(i * 16));
        // The scaled sums, unreduced: each quad's reduced sum times its eq
        // weight by schoolbook halves, one reduction a sum at the end
        // (grid cells 0..9 row-major, then the linear corners).
        let (mut ohi, mut olo) = ([vdupq_n_u8(0); 13], [vdupq_n_u8(0); 13]);
        for quad in quads {
            let mut ghi = [[vdupq_n_u8(0); 3]; 3];
            let mut glo = [[vdupq_n_u8(0); 3]; 3];
            let mut chi = [vdupq_n_u8(0); 4];
            let mut clo = [vdupq_n_u8(0); 4];
            let [p0, p1, p2, p3] = quad.m.map(|b| {
                debug_assert_eq!(b.len(), LIVE_CELLS);
                b.as_ptr() as *const u8
            });
            for y in 0..5usize {
                for xw in 0..5usize {
                    let base = y * 320 + xw * 64;
                    let (d1, d2) = (VIEW1_OFF[xw], VIEW2_OFF[xw]);
                    for z in 0..64usize {
                        let j = base + z;
                        let v1 = (j as isize + d1) as usize;
                        let v2 = (j as isize + d2) as usize;
                        let wq = ld(pw, j);
                        let sc = |x: uint8x16_t| neon::mul(x, wq);
                        // product operands: the two shifted views.
                        let (l00, l01, l10, l11) = (sc(ld(p0, v1)), sc(ld(p1, v1)), sc(ld(p2, v1)), sc(ld(p3, v1)));
                        let (r00, r01, r10, r11) = (ld(p0, v2), ld(p1, v2), ld(p2, v2), ld(p3, v2));
                        let (l0i, l1i) = (veorq_u8(l00, l01), veorq_u8(l10, l11));
                        let (r0i, r1i) = (veorq_u8(r00, r01), veorq_u8(r10, r11));
                        let (li0, li1, lii) = (veorq_u8(l00, l10), veorq_u8(l01, l11), veorq_u8(l0i, l1i));
                        let (ri0, ri1, rii) = (veorq_u8(r00, r10), veorq_u8(r01, r11), veorq_u8(r0i, r1i));
                        let mac = |acc_h: &mut uint8x16_t, acc_l: &mut uint8x16_t, a: uint8x16_t, b: uint8x16_t| {
                            let (h, l) = neon::schoolbook(a, b);
                            *acc_h = veorq_u8(*acc_h, h);
                            *acc_l = veorq_u8(*acc_l, l);
                        };
                        mac(&mut ghi[0][0], &mut glo[0][0], l00, r00);
                        mac(&mut ghi[0][1], &mut glo[0][1], l01, r01);
                        mac(&mut ghi[0][2], &mut glo[0][2], l0i, r0i);
                        mac(&mut ghi[1][0], &mut glo[1][0], l10, r10);
                        if !skip11 {
                            mac(&mut ghi[1][1], &mut glo[1][1], l11, r11);
                        }
                        mac(&mut ghi[1][2], &mut glo[1][2], l1i, r1i);
                        mac(&mut ghi[2][0], &mut glo[2][0], li0, ri0);
                        mac(&mut ghi[2][1], &mut glo[2][1], li1, ri1);
                        mac(&mut ghi[2][2], &mut glo[2][2], lii, rii);
                        // linear corners: wq * (w0 + w2), w2 = the r view.
                        let w0 = [ld(p0, j), ld(p1, j), ld(p2, j), ld(p3, j)];
                        let rr = [r00, r01, r10, r11];
                        for v in 0..corners {
                            mac(&mut chi[v], &mut clo[v], wq, veorq_u8(w0[v], rr[v]));
                        }
                    }
                }
            }
            let e = neon::to_vec(quad.e);
            let mut scale = |i: usize, h: uint8x16_t, l: uint8x16_t| {
                let (h, l) = neon::schoolbook(neon::reduce_vec(h, l), e);
                ohi[i] = veorq_u8(ohi[i], h);
                olo[i] = veorq_u8(olo[i], l);
            };
            for x in 0..3 {
                for yy in 0..3 {
                    scale(3 * x + yy, ghi[x][yy], glo[x][yy]);
                }
            }
            for v in 0..corners {
                scale(9 + v, chi[v], clo[v]);
            }
        }
        let red = |i: usize| neon::reduce(ohi[i], olo[i]);
        let grid: [[F128; 3]; 3] = std::array::from_fn(|x| std::array::from_fn(|yy| red(3 * x + yy)));
        let lc: [F128; 4] = std::array::from_fn(|v| red(9 + v));
        (grid, lc)
    }
}

/// [`chi_grid_quads`] in portable scalar code: the reference the NEON
/// version is checked against, and the implementation off aarch64.
#[cfg_attr(
    all(target_arch = "aarch64", target_feature = "aes", not(test)),
    allow(dead_code, reason = "the NEON kernel replaces it there; tests check against it")
)]
pub(crate) fn chi_grid_quads_scalar(quads: &[Quad<'_>], p_packed: &[F128], skip11: bool) -> ([[F128; 3]; 3], [F128; 4]) {
    chi_grid_quads_rows(quads, p_packed, skip11, 0..5)
}

/// [`chi_grid_quads_scalar`] over the packed rows `ys` only (of `0..5`):
/// the sums over the other rows are the rest of the grid, so a quad's
/// rows can run as separate tasks ([`ChiTable::grid`] with few quads).
#[cfg_attr(
    all(target_arch = "aarch64", target_feature = "aes", not(test)),
    allow(dead_code, reason = "the NEON kernel replaces it there; tests check against it")
)]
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

#[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
pub(crate) use chi_grid_quads_scalar as chi_grid_quads;

/// Per-x-word element offsets of the chi views in the ghost-free packed
/// block (row stride 320 = 5 words): view1 = ((x+1)%5 - x)*64,
/// view2 = ((x+2)%5 - x)*64, so every read stays inside the block.
pub(crate) const VIEW1_OFF: [isize; 5] = [64, 64, 64, 64, -256];
pub(crate) const VIEW2_OFF: [isize; 5] = [128, 128, 128, -192, -192];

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
                m.block(bits, |l| (run << lo) | l, &mut sc, &mut chunk);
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
    /// `chunk` (one packed block, every cell written).
    fn block(&self, bits: &[u64], row: impl Fn(usize) -> usize, (cols, st8): &mut MaterializeScratch, chunk: &mut [MaybeUninit<F128>]) {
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
                            for byte in 0..8usize.min(nb - base) {
                                let idx = ((column >> (byte * 8)) & 0xff) as usize;
                                if idx != 0 {
                                    acc += luts[base + byte][idx];
                                }
                            }
                        }
                        chunk[dst + z].write(acc);
                    }
                }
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
    pub(crate) fn materialize(&mut self, bits: &[u64], nu: usize, ell: usize, rs: &[F128], groups: &Groups) {
        let m = Materialize::new(nu, ell, rs);
        self.slots.clear();
        self.slots.extend_from_slice(&groups.slots);
        self.consts.clear();
        for t in &groups.templates {
            self.consts.extend(template_cells(t));
        }
        let total = groups.own.len() * LIVE_CELLS;
        self.own.clear();
        self.own.reserve(total);
        // About 5.5 µs an own group of 64 blocks.
        let per = par_chunk(groups.own.len(), 5_500);
        self.own.spare_capacity_mut()[..total]
            .par_chunks_mut(LIVE_CELLS)
            .zip_eq(&groups.own)
            .with_min_len(per)
            .for_each_init(|| m.scratch(), |sc, (chunk, &o)| m.block(bits, |hp| groups.row(o, hp), sc, chunk));
        // Safety: every element of own[..total] was written above.
        unsafe { self.own.set_len(total) };
    }

    /// Each template's lookahead terms: the grid's corner value and the linear
    /// corners' value of a quad of four copies at eq weight one (its ∞ cells
    /// are zero).
    pub(crate) fn template_terms(&self, p_packed: &[F128]) -> Vec<(F128, F128)> {
        (0..self.consts.len() / LIVE_CELLS)
            .map(|t| {
                let d = self.block(Slot::Const(t as u32));
                let (g, l) = chi_grid_quads(&[Quad { e: F128::ONE, m: [d; 4] }], p_packed, false);
                debug_assert!(g[2].iter().chain(&[g[0][2], g[1][2]]).all(|&v| v == F128::ZERO), "a constant quad's ∞ cells");
                (g[0][0], l[0])
            })
            .collect()
    }

    /// One lookahead pass over the quads `(b, b + q, b + 2q, b + 3q)`: the
    /// fused grid and linear corners ([`chi_grid_quads`]) at eq weights
    /// `eq_suf[b]`, a constant quad read off `terms`
    /// ([`template_terms`](Self::template_terms)).
    pub(crate) fn grid(&self, eq_suf: &[F128], p_packed: &[F128], terms: &[(F128, F128)], skip11: bool) -> ([[F128; 3]; 3], [F128; 4]) {
        let nq = self.slots.len() / 4;
        let mut mass = vec![F128::ZERO; terms.len()];
        let mut quads = Vec::with_capacity(nq);
        for (b, &e) in eq_suf[..nq].iter().enumerate() {
            match self.quad(b, nq) {
                QuadSlots::Const(t) => mass[t as usize] += e,
                QuadSlots::Mixed(m) => quads.push(Quad { e, m: m.map(|s| self.block(s)) }),
            }
        }
        let zero = || ([[F128::ZERO; 3]; 3], [F128::ZERO; 4]);
        // The last passes hold few quads; off a carry-less multiply a pass
        // is long enough that each quad's five packed rows run as tasks of
        // their own, rather than leave the pool idle. (The NEON pass is
        // short enough that quads alone parallelize it.)
        let few = !cfg!(all(target_arch = "aarch64", target_feature = "aes")) && quads.len() < 2 * rayon::current_num_threads();
        let (mut grid, mut lc) = if few {
            (0..5 * quads.len())
                .into_par_iter()
                .map(|t| chi_grid_quads_rows(&quads[t / 5..t / 5 + 1], p_packed, skip11, t % 5..t % 5 + 1))
                .reduce(zero, add_grid)
        } else {
            // About 16 µs a quad (the deployed proof's χ tail).
            let per = par_chunk(quads.len(), 16_000);
            quads.par_chunks(per.max(1)).map(|c| chi_grid_quads(c, p_packed, skip11)).reduce(zero, add_grid)
        };
        let corners = if skip11 { 3 } else { 4 };
        for (m, &(g, l)) in mass.iter().zip_eq(terms) {
            if *m == F128::ZERO {
                continue;
            }
            let (g, l) = (*m * g, *m * l);
            grid[0][0] += g;
            grid[0][1] += g;
            grid[1][0] += g;
            if !skip11 {
                grid[1][1] += g;
            }
            for v in &mut lc[..corners] {
                *v += l;
            }
        }
        (grid, lc)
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

fn add_grid((mut g, mut l): ([[F128; 3]; 3], [F128; 4]), (g2, l2): ([[F128; 3]; 3], [F128; 4])) -> ([[F128; 3]; 3], [F128; 4]) {
    for x in 0..3 {
        for y in 0..3 {
            g[x][y] += g2[x][y];
        }
    }
    for v in 0..4 {
        l[v] += l2[v];
    }
    (g, l)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The lookahead grid the prover runs agrees with the portable scalar
    /// reference, over three quads, with and without the (1,1) skip, and with
    /// zero weight cells among the real ones.
    #[test]
    fn chi_grid_neon_matches_scalar() {
        let q = 3 * LIVE_CELLS;
        let folded = morps_core::testing::rand_point_hi_first(7, 4 * q);
        let eq_suf = morps_core::testing::rand_point_hi_first(11, q / LIVE_CELLS);
        let mut p_packed = morps_core::testing::rand_point_hi_first(13, LIVE_CELLS);
        for (i, p) in p_packed.iter_mut().enumerate() {
            if i % 7 == 3 {
                *p = F128::ZERO;
            }
        }
        let block = |k: usize| &folded[k * LIVE_CELLS..(k + 1) * LIVE_CELLS];
        let quads: Vec<Quad<'_>> = (0..3).map(|b| Quad { e: eq_suf[b], m: [0, 1, 2, 3].map(|k| block(b + 3 * k)) }).collect();
        for skip11 in [false, true] {
            let want = chi_grid_quads_scalar(&quads, &p_packed, skip11);
            assert_eq!(chi_grid_quads(&quads, &p_packed, skip11), want, "skip11={skip11}");
            assert_ne!(want.0[0][0], F128::ZERO, "a nontrivial grid");
        }
    }
}
