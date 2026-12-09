//! `μ̃(ξ)` as arithmetic: the column sumcheck's terminal weight, species by
//! species, in the verifier's domain (`docs/zk-lincheck.md` §7.3, which has
//! the formula, the species table S1–S7 and their shared pieces).
//!
//! After the `ν` row rounds and the `ν_c` column rounds the terminal is one
//! product, `μ̃(ξ)·ũ(ξ)`, `μ̃(ξ)` the MLE of the batched residual-weight
//! table at `(α ‖ ξ)`, computed from values the verifier holds. The `κ_i` of
//! a fixed slot vector are geometry constants (`Constants`, the handle's); a
//! rank-1 claim's transcript-derived slot vector goes through the
//! [`MapOracle`], one `core.linear_map` call on [`untwisted_duals`] followed
//! by `Sq^i` (§7.4). The pad block's closed form is [`Ctx::pad_block`].
//!
//! The closed forms `R_i`/`C_i` are the truncated tensors' MLEs, never
//! `Ψ(eq(p, ρ))`, the forbidden shortcut of `docs/zk-lincheck.md` §7
//! (pinned below).

use morps_core::mle::product;
use morps_core::sym::{Arith, Constants, LinearMap};
use morps_field::F128;
use morps_field::ZipEq;

use super::layout::Layout;
use morps_artifact::leaf::untwisted_duals;

/// The oracle a caller binds `core.linear_map` to: apply a fixed matrix to
/// a vector of domain values. The verifier binds it to
/// [`morps_core::sym::Source::leaf`], so a tape carries one node per output
/// (`docs/zk-lincheck.md` §7.4); a native caller binds it to
/// [`morps_core::sym::Leaf::eval`] on the same matrix.
pub type MapOracle<'a, V> = &'a mut dyn FnMut(&LinearMap, &[V]) -> Vec<V>;

/// An application constraint's rank-1 tensor part in the value ring (S1):
/// the column point, the row point and the `w` slot weights (the order
/// [`super::protocol::ConstraintSource::values`] lists them in), with the
/// committed row count the block covers. On the verifier's path the point is
/// statement data, so its Frobenius orbit is a chain of `Arith::square`.
pub struct RankOne<V> {
    /// `p_r`, LSB-first: `≤ ν` coordinates (a shorter point lifts with Boolean
    /// zeros), or more under a row map, whose logical row cube can exceed ν.
    pub row_point: Vec<V>,
    /// `p_c`, LSB-first, `cbits` coordinates.
    pub col_point: Vec<V>,
    /// The `w` slot weights, batching power **not** folded in.
    pub w_slots: Vec<V>,
    /// Committed rows the block covers (`≤ 2^{|p_r|}`).
    pub n_rows: usize,
}

/// One bit-weighted sparse cell (S3): a fixed slot vector scaled by one
/// value, carried as its `κ_i[w]` (constants of the shape) and the
/// coefficient. `Ψ` is F₂-linear but not `T`-linear in the weights, so the
/// coefficient folds into `L`: the residual weight is
/// `Σ_i eq(r'',i)·(L·c)^{2^i}·κ_i[w]`.
pub struct BitCell<V> {
    /// Committed row.
    pub row: usize,
    /// Cube column.
    pub col: usize,
    /// `κ_i[w]` of the cell's fixed slot vector, `w` of them.
    pub kappa: Box<[F128]>,
    /// The coefficient scaling `w`, or `None` for the constant one.
    pub coeff: Option<V>,
}

/// One `CellShape::Field` cell (S2): a whole field element with a
/// coefficient, no bit form.
pub struct FieldCell<V> {
    /// Committed row.
    pub row: usize,
    /// Cube column.
    pub col: usize,
    /// The coefficient, in the value ring.
    pub g: V,
}

/// A field tensor (S7, `morps_core::cs::FieldTensor`): the aligned run of `2^k`
/// field cells from committed column `col` of committed row `row`, read at
/// `point` (`k` coordinates, LSB-first) with coefficient `g`.
pub struct TensorCells<V> {
    /// Committed row.
    pub row: usize,
    /// The first cube column, a multiple of `2^k`.
    pub col: usize,
    /// The point over the block, LSB-first.
    pub point: Vec<V>,
    /// The coefficient, in the value ring.
    pub g: V,
}

/// One application constraint's contribution to `μ̃(ξ)`, as the species it
/// can carry, with its batching power `L`. They add, since the
/// residual-weight map is F₂-linear in the slot weights.
pub struct Species<V> {
    /// `L`, the constraint's batching coefficient.
    pub pow: V,
    /// Its rank-1 tensor part, when it has one.
    pub rank1: Option<RankOne<V>>,
    /// Its bit-weighted sparse cells.
    pub bits: Vec<BitCell<V>>,
    /// Its field cells.
    pub fields: Vec<FieldCell<V>>,
    /// Its field tensors.
    pub tensors: Vec<TensorCells<V>>,
}

// R2 and R3 are field constraints (`docs/zk-lincheck.md` §2): a field
// cell's residual weight is its coefficient, so they take no `κ`. An
// `Explicit` cell takes `twist::kappa_of` of its own slot vector (S3).

use morps_core::mle::frobenius_chain as frobenius;

/// The shared pieces of `docs/zk-lincheck.md` §7.3, built once per batch.
pub struct Ctx<V: Arith> {
    /// The orbit values' batching weights `ω`: `ω_0 = 1` and `ω_i = eq(r'', i)`
    /// for `i ≥ 1`, read from the `core.eq_table` call at `r''`.
    eq_r: Vec<V>,
    /// `1 + eq(r'', 0)`: what position 0 of the pad block adds to `eq(r'', 0)`
    /// ([`Ctx::pad_block`]).
    eq0_delta: V,
    /// `r''`'s coordinates (coordinate `l` ↔ bit `l` of the orbit index), which
    /// [`Ctx::pad_block`] needs; every other species reads `eq_r`.
    r: Vec<V>,
    /// `(α_l, 1 + α_l)` per row bit, LSB-first.
    alpha: Vec<(V, V)>,
    /// `(ξ_l, 1 + ξ_l)` per column bit, LSB-first.
    xi: Vec<(V, V)>,
    /// The number of Frobenius powers, 128: `eq(r'')`'s length.
    width: usize,
    /// The shape's constants (`κ`) in the value ring: the handle's.
    k: Constants<V>,
}

impl<V: Arith> Ctx<V> {
    /// `Ψ_w(L) = Σ_i κ_i[w]·eq(r'',i)·L^{2^i}` for a constant weight vector.
    fn psi_const(&self, e: &[V], kappa: &[F128]) -> V {
        let mut acc = V::zero();
        for (ei, &kap) in e.iter().zip_eq(kappa.iter()) {
            acc = acc.add(&ei.mul(&self.k.constant(kap)));
        }
        acc
    }

    /// The batch's pieces from its points.
    ///
    /// - `eq_r`: the `w` outputs of `core.eq_table` at `r''`, one per
    ///   Frobenius power.
    /// - `r_pp`: `r''` itself, for the pad species ([`Ctx::pad_block`]).
    /// - `alpha_lsb`, `xi_lsb`: the row and column points, LSB-first (the
    ///   sumcheck challenges reversed).
    pub fn new(k: Constants<V>, eq_r: &[V], r_pp: &[V], alpha_lsb: &[V], xi_lsb: &[V]) -> Self {
        let width = eq_r.len();
        assert_eq!(width, morps_field::PACKING, "μ̃: one eq(r'') weight a Frobenius power");
        assert_eq!(1usize << r_pp.len(), width, "μ̃: r'' is the 7 packing coordinates");
        // **No contraction.** The orbit values are batched by `eq(r'', i)`
        // outright, so the per-power weight *is* the leaf's output, but for
        // entry 0, which is 1 (`docs/zk-lincheck.md` §3.2).
        let mut omega = eq_r.to_vec();
        let eq0 = std::mem::replace(&mut omega[0], V::one());
        let eq0_delta = V::one().add(&eq0);
        let pairs = |p: &[V]| -> Vec<(V, V)> { p.iter().map(|a| (a.clone(), V::one().add(a))).collect() };
        Self { eq_r: omega, eq0_delta, r: r_pp.to_vec(), alpha: pairs(alpha_lsb), xi: pairs(xi_lsb), width, k }
    }

    /// `eq(a, idx)` at a Boolean index over `pairs`' coordinates:
    /// `Π_l (a_l if bit l else 1 + a_l)`.
    fn eq_at(pairs: &[(V, V)], idx: usize) -> V {
        debug_assert!(idx >> pairs.len() == 0, "index {idx} past the cube");
        product(pairs.iter().enumerate().map(|(l, (a, na))| if (idx >> l) & 1 == 1 { a.clone() } else { na.clone() }))
    }

    /// `eq(α, x)·eq(ξ, j)` for one fixed cell: `ν + ν_c` products.
    fn cell_eq(&self, row: usize, col: usize) -> V {
        Self::eq_at(&self.alpha, row).mul(&Self::eq_at(&self.xi, col))
    }

    /// `e_i = eq(r'', i)·L^{2^i}`, the per-constraint half of every twisted
    /// species.
    fn effective(&self, pow: &V) -> Vec<V> {
        let l = frobenius(pow, self.width);
        self.eq_r.iter().zip_eq(l).map(|(e, li)| e.mul(&li)).collect()
    }

    /// S6's pad block in closed form (`docs/packing-field.md` §3.1). Pad cell
    /// `π_j` has residual weight `eq(r'', j)` and position 0, `ζ`, weight 1,
    /// so the block contributes `Σ_j ω_j·eq(α, x_j)·eq(ξ, c_j)`.
    ///
    /// On the aligned `2^a × 2^{7−a}` block, the low `a` bits of `j` are
    /// the row and the rest the column offset from `c₀` (a multiple of the
    /// block's width), `eq(r'', j)` splits along the same cut, and with
    /// `a_l` the free coordinates of `α` and `ξ` below that cut and `S` the
    /// Boolean tails above it,
    ///
    /// ```text
    /// B = S·( Π_l (1 + r''_l + a_l) + (1 + eq(r'', 0))·Π_l (1 + a_l) )
    /// ```
    ///
    /// using `Σ_{b∈{0,1}} eq(r,b)·eq(α,b) = 1 + r + α` in characteristic 2.
    /// `a` and `c₀` are the layout's ([`Layout::pad_log_rows`],
    /// [`Layout::pad_col0`]); the block's first row is 0.
    fn pad_block(&self, a: usize, c0: usize) -> V {
        let hi = self.width.trailing_zeros() as usize - a;
        debug_assert!(a <= self.alpha.len() && hi <= self.xi.len());
        debug_assert_eq!(c0 % (1usize << hi), 0, "the pad block must be column-aligned");
        let (r0, h0) = (0usize, c0 >> hi);
        let tail = product(
            (a..self.alpha.len())
                .map(|l| {
                    let (x, nx) = &self.alpha[l];
                    if (r0 >> (l - a)) & 1 == 1 { x.clone() } else { nx.clone() }
                })
                .chain((hi..self.xi.len()).map(|l| {
                    let (x, nx) = &self.xi[l];
                    if (h0 >> (l - hi)) & 1 == 1 { x.clone() } else { nx.clone() }
                })),
        );
        let tensor =
            product((0..a).map(|l| V::one().add(&self.r[l]).add(&self.alpha[l].0)).chain((0..hi).map(|l| V::one().add(&self.r[a + l]).add(&self.xi[l].0))));
        let origin = product((0..a).map(|l| self.alpha[l].1.clone()).chain((0..hi).map(|l| self.xi[l].1.clone())));
        tail.mul(&tensor.add(&self.eq0_delta.mul(&origin)))
    }

    /// The ragged prefix sum `P(a, n) = Σ_{x < n} eq(a, x)` by the dyadic walk
    /// (`docs/zk-lincheck.md` §7.3): block `[h·2^k, (h+1)·2^k)` contributes
    /// `eq(a_{≥k}, h)`.
    fn prefix(&self, n: usize) -> V {
        let f: Vec<[V; 2]> = self.alpha.iter().map(|(a, na)| [na.clone(), a.clone()]).collect();
        morps_core::mle::prefix_sum(&f, &vec![V::one(); f.len() + 1], n as u64)
    }

    /// The parity-weighted prefix sum `P_g(a, n) = Σ_{x < n} g(x)·eq(a, x)`,
    /// `g` the coordinate sum (`commit::row_parity`; in characteristic 2 the MLE
    /// of parity is `Σ_l a_l`): block `[h·2^k, (h+1)·2^k)` contributes
    /// `eq(a_{≥k}, h)·(g(h) + Σ_{l<k} a_l)`.
    fn prefix_parity(&self, n: usize) -> V {
        let nu = self.alpha.len();
        debug_assert!(n <= 1usize << nu);
        // `low[k] = Σ_{l<k} a_l`, the free coordinates' parity MLE.
        let mut low = Vec::with_capacity(nu + 1);
        low.push(V::zero());
        for k in 0..nu {
            low.push(low[k].add(&self.alpha[k].0));
        }
        if n == 1usize << nu {
            // The whole cube is one block with no fixed bits: the MLE of
            // parity at `a`, which in characteristic 2 is `Σ_l a_l`.
            return low[nu].clone();
        }
        let mut s = V::zero();
        let mut suf = V::one();
        for k in (0..nu).rev() {
            let (a, na) = &self.alpha[k];
            if (n >> k) & 1 == 1 {
                // The block's fixed high bits are `n`'s above `k`, and
                // bit `k` is zero, so `g(h)` is their parity.
                let mut term = low[k].clone();
                if (n >> (k + 1)).count_ones() & 1 == 1 {
                    term = term.add(&V::one());
                }
                s = s.add(&suf.mul(na).mul(&term));
                suf = suf.mul(a);
            } else {
                suf = suf.mul(na);
            }
        }
        s
    }

    /// S1's row factor at one point, `R = Σ_{x < n} eq(α, x)·eq(p, x)`: the
    /// one-shot form of [`PairPrefix`], for tests against
    /// `protocol::reference::orbit_pair_prefix`. `p` may be shorter than ν
    /// (missing coordinates Boolean zeros, `n ≤ 2^{|p|}`) or longer, under a row
    /// map (`docs/zk-lincheck.md` §1), whose extra coordinates contribute the
    /// tail `Π_{l ≥ ν}(1 + p_l)`.
    #[cfg(test)]
    fn row_factor(&self, p: &[V], n: usize) -> V {
        PairPrefix::new(&self.alpha, p, n).at()
    }

    /// S1's column factor at one point, `C = Σ_{c < 2^{|p|}} eq(ξ, c)·eq(p, c)`:
    /// the one-shot form of the column [`PairPrefix`] the rank-1 loop keeps,
    /// `Π_{l<cbits}(1 + ξ_l + p_l)·Π_{cbits ≤ l < ν_c}(1 + ξ_l)` (the claim's
    /// columns zero-extended to the column cube), for tests.
    #[cfg(test)]
    fn col_factor(&self, p: &[V]) -> V {
        PairPrefix::new(&self.xi, p, 1usize << p.len()).at()
    }
}

/// The ragged pair-prefix sum across the Frobenius orbit,
/// `Σ_{x<n} eq(a, x)·eq(p^{(2^i)}, x)` for `i = 0, 1, …` in turn
/// (`docs/zk-lincheck.md` §7.3, `docs/zk-lincheck.md` §7.3). `[0, n)` is
/// covered by aligned dyadic blocks; a block's sum is
///
/// ```text
/// eq(a_{≥k}, h) · eq(p^{(2^i)}_{≥k}, h) · Π_{l<k}(1 + a_l + p_l^{(2^i)})
/// ```
///
/// where the middle factor is `eq(p_{≥k}, h)^{2^i}` (a Boolean index), so it
/// is computed once and squared per power ([`Arith::square`], no gate). The
/// free products are summed by Horner,
/// `R = (…(M^{(K)}·s_{K−1} + M^{(K−1)})…)·s_0 + M^{(0)}` with
/// `s_l = 1 + a_l + p_l^{(2^i)}` and `M^{(k)}` level `k`'s monomials: `K`
/// multiplications a power plus one per block. Of the two covers (`n`'s
/// digits, or the `2^ρ` cube plus the blocks of `[n, 2^ρ)`) the cheaper is
/// taken ([`Cover::cost`]). `p` may be shorter than `a`'s pairs (Boolean
/// zeros) or longer (a row map's logical rows); both tails are factors of a
/// block's fixed half. Used by `Ctx::row_factor` over `α` and by the
/// column factor over `ξ`.
struct PairPrefix<V: Arith> {
    /// `1 + a_l`, `l < k_max`: the free coordinates' fixed half.
    na: Vec<V>,
    /// `p_l^{(2^i)}`, `l < k_max`, at the power reached so far.
    p_low: Vec<V>,
    /// The cover's blocks, each with its two halves.
    blocks: Vec<PrefixBlock<V>>,
}

/// One aligned block of a [`PairPrefix`]'s cover: its free coordinates and
/// the two halves of its fixed ones, each a list of at most one factor (the
/// empty list is the empty product, never written as `1·x`, which the
/// counting domain would count).
struct PrefixBlock<V: Arith> {
    /// `k`: the block's free low coordinates.
    k: usize,
    /// `eq(a_{≥k}, h)`: no point in it, never touched again.
    fixed: Vec<V>,
    /// `eq(p_{≥k}, h)^{2^i}` at the power reached so far.
    twisted: Vec<V>,
}

/// A product as a list of at most one factor: the empty product is the
/// empty list ([`PrefixBlock`]).
fn factor<V: Arith>(mut it: impl Iterator<Item = V>) -> Vec<V> {
    match it.next() {
        None => Vec::new(),
        Some(first) => vec![it.fold(first, |a, b| a.mul(&b))],
    }
}

/// A cover of `[0, n)` by aligned dyadic blocks, as `(k, h)` pairs: block
/// `[h·2^k, (h+1)·2^k)`, the sum over the list **in characteristic 2**
/// being the indicator of `[0, n)`.
struct Cover(Vec<(usize, usize)>);

impl Cover {
    /// `n`'s own digits: for each set bit `k`, the block of indices that
    /// agree with `n` above `k` and have bit `k` clear.
    fn direct(n: usize) -> Self {
        Self((0..usize::BITS as usize).rev().filter(|&k| (n >> k) & 1 == 1).map(|k| (k, (n >> k) ^ 1)).collect())
    }

    /// The whole `2^ρ` cube, `ρ = ⌈log₂ n⌉`, plus the blocks of `[n, 2^ρ)`
    /// — `x ≥ n` iff at the highest bit where `x` and `n − 1` differ, `x`
    /// has the one — which in characteristic 2 is `[0, n)`. `n ≥ 1`.
    fn complement(n: usize) -> Self {
        let rho = morps_core::mle::log2_ceil(n);
        let m = n - 1;
        let mut out = vec![(rho, 0)];
        out.extend((0..rho).rev().filter(|&k| (m >> k) & 1 == 0).map(|k| (k, (m >> k) | 1)));
        Self(out)
    }

    /// Multiplications a power over sides of `na` and `np` coordinates, as
    /// [`PairPrefix::at`] spends them: a single block is the flat product;
    /// otherwise each block's monomial and one Horner step a level below the
    /// widest, the first free when the widest level's monomial is empty.
    fn cost(&self, na: usize, np: usize) -> usize {
        let sides = |k: usize| usize::from(k < na) + usize::from(k < np);
        let top = self.0.iter().map(|&(k, _)| k).max().unwrap_or(0);
        if let [(k, _)] = self.0[..] {
            return k.saturating_sub(1) + (usize::from(k > 0) + sides(k)).saturating_sub(1);
        }
        let monomials: usize = self.0.iter().map(|&(k, _)| sides(k).saturating_sub(1)).sum();
        let at_top: Vec<usize> = self.0.iter().filter(|&&(k, _)| k == top).map(|&(k, _)| sides(k)).collect();
        let empty_top = at_top == [0];
        monomials + top - usize::from(empty_top && top > 0)
    }

    /// The cheaper of the two covers; `n = 0` is the empty one.
    fn cheapest(n: usize, na: usize, np: usize) -> Self {
        if n == 0 {
            return Self(Vec::new());
        }
        let (d, c) = (Self::direct(n), Self::complement(n));
        if c.cost(na, np) < d.cost(na, np) { c } else { d }
    }
}

impl<V: Arith> PairPrefix<V> {
    /// The tables at power 0, for `pairs` = `(a_l, 1 + a_l)` and the point `p`,
    /// over the indices below `n ≤ 2^{min(|pairs|, |p|)}`.
    fn new(pairs: &[(V, V)], p: &[V], n: usize) -> Self {
        debug_assert!(n <= 1usize << pairs.len().min(p.len()), "the prefix {n} fits both sides' cubes");
        let cover = Cover::cheapest(n, pairs.len(), p.len());
        let k_max = cover.0.iter().map(|&(k, _)| k).max().unwrap_or(0);
        // `eq(·_{≥k}, h)` over one side: bit `l − k` of `h` picks `x_l` or
        // `1 + x_l`, and past `ρ` every bit is zero.
        let blocks = cover
            .0
            .iter()
            .map(|&(k, h)| {
                let bit = |l: usize| (h >> (l - k)) & 1 == 1;
                PrefixBlock {
                    k,
                    fixed: factor((k..pairs.len()).map(|l| {
                        let (a, na) = &pairs[l];
                        if bit(l) { a.clone() } else { na.clone() }
                    })),
                    twisted: factor((k..p.len()).map(|l| if bit(l) { p[l].clone() } else { V::one().add(&p[l]) })),
                }
            })
            .collect();
        Self { na: pairs[..k_max].iter().map(|(_, na)| na.clone()).collect(), p_low: p[..k_max].to_vec(), blocks }
    }

    /// The sum at the power reached so far.
    fn at(&self) -> V {
        // `s_l = 1 + a_l + p_l^{(2^i)}`, the free coordinate's pair sum.
        let pair_sum = |l: usize| self.na[l].add(&self.p_low[l]);
        let monomial = |b: &PrefixBlock<V>| b.fixed.iter().chain(&b.twisted).cloned().collect::<Vec<V>>();
        // One block: the flat product, the free chain low to high and then
        // the block's halves — never a `1·x`.
        if let [b] = &self.blocks[..] {
            let free = factor((0..b.k).map(pair_sum));
            return product(free.into_iter().chain(monomial(b)));
        }
        // More: Horner from the widest level down, `acc` a list of at most
        // one factor so that the whole cube's empty monomial is no `1·x`.
        if self.blocks.is_empty() {
            return V::zero();
        }
        let top = self.blocks.iter().map(|b| b.k).max().unwrap_or(0);
        let summed = |k: usize, from: V| -> V { self.blocks.iter().filter(|b| b.k == k).fold(from, |s, b| s.add(&product(monomial(b).into_iter()))) };
        let mut acc: Vec<V> = match self.blocks.iter().filter(|b| b.k == top).collect::<Vec<_>>()[..] {
            [b] if b.fixed.is_empty() && b.twisted.is_empty() => Vec::new(),
            _ => vec![summed(top, V::zero())],
        };
        for k in (0..top).rev() {
            let step = match acc.pop() {
                None => pair_sum(k),
                Some(a) => a.mul(&pair_sum(k)),
            };
            acc.push(summed(k, step));
        }
        acc.pop().unwrap_or_else(V::one)
    }

    /// Step to the next Frobenius power: every value with the point in it
    /// squared.
    fn advance(&mut self) {
        for v in self.p_low.iter_mut().chain(self.blocks.iter_mut().flat_map(|b| b.twisted.iter_mut())) {
            *v = v.square();
        }
    }
}

/// `μ̃(ξ)` for one batch, in the verifier's domain (`docs/zk-lincheck.md`
/// §7.3).
///
/// - `ctx`: the batch's points ([`Ctx::new`]).
/// - `app`: the application constraints in λ order, each with its power.
/// - `mask_pows`: the batching coefficients of R1′, R2, R3 in
///   `for_each_constraint` order, empty when the layout has no mask region.
///   `mask_pows[0]` is R1′'s constant `1` and appears in no product.
/// - `map`: the [`MapOracle`] for [`untwisted_duals`], called once per
///   rank-1 species.
pub fn mu_at<V: Arith>(layout: &Layout, ctx: &Ctx<V>, app: &[Species<V>], mask_pows: &[V], map: MapOracle<'_, V>) -> V {
    assert_eq!(ctx.alpha.len(), layout.nu(), "μ̃: α is the ν row coordinates");
    assert_eq!(ctx.xi.len(), layout.nu_cols(), "μ̃: ξ is the ν_c column coordinates");
    assert_eq!(mask_pows.len(), if layout.masks() { 3 } else { 0 }, "μ̃: one coefficient per mask constraint, and none without a mask region");
    let mut acc = V::zero();
    for s in app {
        acc = acc.add(&constraint(layout, ctx, s, map));
    }
    if !mask_pows.is_empty() {
        acc = acc.add(&masks(layout, ctx, mask_pows));
    }
    acc
}

/// One application constraint: S1 + S2 + S3, which add because the
/// residual-weight map is F₂-linear in the slot weights.
fn constraint<V: Arith>(layout: &Layout, ctx: &Ctx<V>, s: &Species<V>, map: MapOracle<'_, V>) -> V {
    // The witness region, `[0, support_rows) × [0, wit_cols)`, and
    // **mask-region isolation** (`docs/zk-lincheck.md` §1's rule). The
    // region is past `wit_cols`, so the witness-region bound is the whole
    // of it.
    let isolated = |row: usize, col: usize| {
        assert!(row < layout.support_rows() && col < layout.wit_cols, "application constraint touches non-witness cell ({row},{col})");
    };
    // **Isolation by alphabet** (`docs/packing-field.md` §2):
    // a bit-weighted species may carry weight on a `P`-row only, since the
    // bit witness is the `P`-rows. Field cells are exempt and sit in either
    // alphabet.
    let bit_isolated = |row: usize, col: usize| {
        isolated(row, col);
        assert!(row < layout.p_rows(), "bit-weighted species touches L-row {row} (isolation by alphabet)");
    };
    let mut acc = V::zero();
    // The λ-power's own Frobenius orbit against `eq(r'')`, shared by the
    // constraint's twisted species (S1 and S3) and built only for them.
    let e = (s.rank1.is_some() || !s.bits.is_empty()).then(|| ctx.effective(&s.pow));

    // **S1** — `Σ_i κ_i[w]·eq(r'',i)·L^{2^i}·R_i·C_i`, the twist identity's
    // T2/T3 with the column side evaluated at `ξ` rather than tabulated
    // (`docs/zk-lincheck.md` §7.2, §7.3). The forbidden shortcut is not
    // taken: `R_i` and `C_i` are the truncated tensors' MLEs.
    if let Some(r1) = &s.rank1 {
        let e = e.as_ref().expect("built for a rank-1 part");
        let cols_ok = 1usize << r1.col_point.len() <= layout.wit_cols;
        assert!(r1.n_rows <= layout.support_rows() && cols_ok, "rank-1 constraint exceeds the witness region");
        assert!(r1.n_rows <= 1usize << r1.row_point.len().min(layout.nu()), "rank-1 row point inconsistent with the ν-cube");
        assert_eq!(r1.w_slots.len(), ctx.width, "a rank-1 term has one slot weight per packing slot");
        assert!(r1.n_rows <= layout.p_rows(), "rank-1 tensor reaches an L-row (isolation by alphabet)");
        // **The `κ` trick** (`docs/zk-lincheck.md` §7.4). `κ_i[w] = Σ_u
        // β_u^∨·w_u^{2^i}`, written out, is 128 squarings of the slot vector
        // and a 128×128 contraction against `β^∨` — 16,256 `Sq` and 16,384
        // constant multiplications. Frobenius is an automorphism, so the
        // whole of it is
        //
        // ```text
        //   κ_i[w] = (Σ_u (β_u^∨)^{2^{128−i}}·w_u)^{2^i} = Sq^i(t_i),
        //   t = untwisted_duals · w
        // ```
        //
        // — one call of `core.linear_map` on the 128 weights, then `i`
        // squarings for output `i`, 8,128 in all. Pinned against
        // `twist::kappa_of` by `the_rank_one_species_is_the_kappa_sum`
        // here and by `cart`'s `the_untwisted_map_and_a_frobenius_chain_are_kappa`.
        let t = map(untwisted_duals(), &r1.w_slots);
        assert_eq!(t.len(), ctx.width, "the untwisted map has one output per Frobenius power");
        // The point's orbit is walked a power at a time by squaring, which
        // a recursion prices as wiring. The row factor is a ragged prefix
        // sum whose Boolean halves are built once for the claim's own point
        // and squared from power to power ([`PairPrefix`]); so is the column
        // factor over the claim's own column coordinates. The coordinates
        // past them give one factor `Π (1 + ξ_l)`, the same at every power,
        // multiplied in once after the sum (`docs/zk-pads.md` §4.5 R3).
        let (own, tail) = ctx.xi.split_at(r1.col_point.len().min(ctx.xi.len()));
        let mut rows = PairPrefix::new(&ctx.alpha, &r1.row_point, r1.n_rows);
        let mut cols = PairPrefix::new(own, &r1.col_point, 1usize << r1.col_point.len());
        let mut part = V::zero();
        for (i, ei) in e.iter().enumerate() {
            let mut kappa = t[i].clone();
            for _ in 0..i {
                kappa = kappa.square();
            }
            let cbar = kappa.mul(ei);
            part = part.add(&cbar.mul(&rows.at()).mul(&cols.at()));
            if i + 1 < ctx.width {
                rows.advance();
                cols.advance();
            }
        }
        if !tail.is_empty() {
            part = part.mul(&product(tail.iter().map(|(_, na)| na.clone())));
        }
        acc = acc.add(&part);
    }

    // **S3** — a bit-weighted sparse cell's residual weight is
    // `Σ_u β_u^∨·Λ′(L·c·w_u) = Σ_i eq(r'',i)·(L·c)^{2^i}·κ_i[w]`: `Ψ` is
    // F₂-linear in `w` and *not* `T`-linear, so the coefficient folds
    // into `L` and `κ` stays the constant vector's.
    for cell in &s.bits {
        bit_isolated(cell.row, cell.col);
        let e = e.as_ref().expect("built for the bit cells");
        let psi = match &cell.coeff {
            None => ctx.psi_const(e, &cell.kappa),
            Some(c) => {
                let cp = frobenius(c, ctx.width);
                let mut a = V::zero();
                for ((ei, ci), &kap) in e.iter().zip_eq(cp.iter()).zip_eq(cell.kappa.iter()) {
                    a = a.add(&ei.mul(&ci.mul(&ctx.k.constant(kap))));
                }
                a
            }
        };
        acc = acc.add(&psi.mul(&ctx.cell_eq(cell.row, cell.col)));
    }

    // **S2** — a field cell has no bit form, so its residual weight is
    // the coefficient itself: `L·g·eq(α,x)·eq(ξ,j)`.
    for cell in &s.fields {
        isolated(cell.row, cell.col);
        acc = acc.add(&s.pow.mul(&cell.g).mul(&ctx.cell_eq(cell.row, cell.col)));
    }

    // **S7** — a field tensor is `2^k` field cells, each at residual
    // weight `L·g·eq(p, c)`; over the aligned run
    // `Σ_c eq(p, c)·eq(ξ_{<k}, c) = Π_{l<k}(1 + p_l + ξ_l)` in
    // characteristic 2, and the row and the columns above the run are one
    // Boolean prefix: `ν + ν_c` products, no table.
    for t in &s.tensors {
        let k = t.point.len();
        isolated(t.row, t.col);
        isolated(t.row, t.col + (1usize << k) - 1);
        debug_assert!(t.col.is_multiple_of(1usize << k) && k <= ctx.xi.len(), "S7: an aligned run of one row");
        let low = product(t.point.iter().zip_eq(&ctx.xi[..k]).map(|(p, (x, _))| V::one().add(p).add(x)));
        let high = Ctx::eq_at(&ctx.xi[k..], t.col >> k);
        acc = acc.add(&s.pow.mul(&t.g).mul(&Ctx::eq_at(&ctx.alpha, t.row)).mul(&low).mul(&high));
    }
    acc
}

/// The three mask constraints (S4, S5, S6), from the layout alone.
fn masks<V: Arith>(layout: &Layout, ctx: &Ctx<V>, pows: &[V]) -> V {
    let n_s = layout.support_rows();
    // **S6, R1′ — at coefficient 1** (`docs/packing-field.md` §3.1), so
    // `pows[0]` is the constant one and multiplies nothing: the pad
    // block's closed form, `ζ` at its position 0, and that is the whole
    // species. No `e_i` set, no `Ψ`, no constant map.
    let mut acc = ctx.pad_block(layout.pad_log_rows(), layout.pad_col0());

    // **S4, R2** — `Z₁` named as a `Field` cell on every support row, so
    // the residual weight is `L` outright on its column.
    acc = acc.add(&pows[1].mul(&ctx.prefix(n_s)).mul(&Ctx::eq_at(&ctx.xi, layout.z1_col())));

    // **S5, R3** — the same on `Z₂`'s odd-parity support rows, whose
    // prefix sum carries the parity pattern.
    acc.add(&pows[2].mul(&ctx.prefix_parity(n_s)).mul(&Ctx::eq_at(&ctx.xi, layout.z2_col())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ligero::commit::row_parity;
    use crate::ligero::fast::{lambda_map, residual_weight_fast};
    use crate::ligero::twist;
    use morps_field::{LOG_PACKING, PACKING, eq_table};

    // The reference forms below are written at the full width, the one
    // P3a builds.
    const D: usize = PACKING;
    const KAPPA: usize = LOG_PACKING;
    use morps_core::sym::Leaf;
    use morps_core::testing::SplitMix;

    fn rand_point(rng: &mut SplitMix, n: usize) -> Vec<F128> {
        (0..n).map(|_| rng.f128()).collect()
    }

    /// A context at a random `(r'', α, ξ)`, with `α`, `r''` and its eq table.
    #[allow(clippy::type_complexity, reason = "a test fixture: the context and the points it was built from")]
    fn ctx_of(rng: &mut SplitMix, nu: usize, nu_c: usize) -> (Ctx<F128>, Vec<F128>, [F128; KAPPA], Vec<F128>) {
        let mut rpp = [F128::ZERO; KAPPA];
        for r in rpp.iter_mut() {
            *r = rng.f128();
        }
        let eq = eq_table(&rpp[..]);
        let alpha = rand_point(rng, nu);
        let xi = rand_point(rng, nu_c);
        let ctx = Ctx::new(Constants::ring(), &eq, &rpp, &alpha, &xi);
        (ctx, alpha, rpp, eq)
    }

    /// The dyadic prefix sums `P(a, n)` and `P_g(a, n)` against direct cube
    /// sums, for several ragged `n`.
    #[test]
    fn the_dyadic_prefix_sums_are_the_cube_sums() {
        let mut rng = SplitMix(0x9001);
        for nu in 2..6usize {
            let (ctx, alpha, _, _) = ctx_of(&mut rng, nu, 1);
            for n in 0..=(1usize << nu) {
                let mut want = F128::ZERO;
                let mut want_g = F128::ZERO;
                for x in 0..n {
                    let e = morps_core::mle::eq_at(&alpha, x as u64);
                    want += e;
                    if row_parity(x) {
                        want_g += e;
                    }
                }
                assert_eq!(ctx.prefix(n), want, "P(α, {n}) at ν = {nu}");
                assert_eq!(ctx.prefix_parity(n), want_g, "P_g(α, {n}) at ν = {nu}");
            }
        }
    }

    /// `R_i` against `orbit_pair_prefix`, power for power, including the
    /// subcube lift of a point shorter than ν.
    #[test]
    fn the_row_factor_is_the_orbit_pair_prefix() {
        let mut rng = SplitMix(0x9002);
        for nu in 2..6usize {
            for short in 0..=1usize {
                let (ctx, alpha, _, _) = ctx_of(&mut rng, nu, 1);
                let width = nu - short;
                let p = rand_point(&mut rng, width);
                let mut lifted = p.clone();
                lifted.resize(nu, F128::ZERO);
                for n in [1usize, 2, (1 << width) - 1, 1 << width] {
                    if n == 0 || n > 1 << width {
                        continue;
                    }
                    let want = crate::ligero::protocol::reference::orbit_pair_prefix(&lifted, &alpha, n);
                    let mut cur = p.clone();
                    for w in want.iter() {
                        assert_eq!(ctx.row_factor(&cur, n), *w, "ν = {nu}, |p| = {width}, n = {n}");
                        for c in cur.iter_mut() {
                            *c = c.square();
                        }
                    }
                }
            }
        }
    }

    /// The ragged pair prefix, carried across the orbit, against
    /// `orbit_pair_prefix` at every power and the brute-force sum at several,
    /// for every `n ∈ 1..=2^ρ` at small `ρ`, with the point shorter than, as
    /// long as, and longer than the pairs. Built at power 0 and advanced by
    /// squaring, as the rank-1 loop uses it.
    #[test]
    fn the_ragged_pair_prefix_is_the_cube_sum_at_every_n() {
        let mut rng = SplitMix(0x900A);
        let checked = [0usize, 1, 2, 5, 63, 127];
        for na in 1..=5usize {
            for np in [na.saturating_sub(1).max(1), na, na + 2] {
                let rho = na.min(np);
                for n in 1..=(1usize << rho) {
                    let alpha = rand_point(&mut rng, na);
                    let p = rand_point(&mut rng, np);
                    let pairs: Vec<(F128, F128)> = alpha.iter().map(|&a| (a, F128::ONE + a)).collect();
                    // The reference over the pairs' cube: the point lifted
                    // with zeros or cut to it, the cut coordinates' zero
                    // bits a tail raised with the power.
                    let mut fitted = p.clone();
                    fitted.resize(na, F128::ZERO);
                    let tail = p.iter().skip(na).fold(F128::ONE, |t, x| t * (F128::ONE + *x));
                    let walk = crate::ligero::protocol::reference::orbit_pair_prefix(&fitted, &alpha, n);
                    let mut pp = PairPrefix::new(&pairs, &p, n);
                    let (mut p_tw, mut t) = (p.clone(), tail);
                    for (i, w) in walk.iter().enumerate() {
                        let got = pp.at();
                        assert_eq!(got, *w * t, "the walk: |a| = {na}, |p| = {np}, n = {n}, power {i}");
                        if checked.contains(&i) {
                            let brute = (0..n).fold(F128::ZERO, |s, x| s + morps_core::mle::eq_at(&alpha, x as u64) * morps_core::mle::eq_at(&p_tw, x as u64));
                            assert_eq!(got, brute, "the cube: |a| = {na}, |p| = {np}, n = {n}, power {i}");
                        }
                        pp.advance();
                        for x in p_tw.iter_mut() {
                            *x = x.square();
                        }
                        t = t.square();
                    }
                }
            }
        }
    }

    /// The cover's price is the multiplications [`PairPrefix::at`] does,
    /// counted in the counting domain, at every `n`: `ρ − 1` at a power of two,
    /// one more a row or two either side.
    #[test]
    fn the_ragged_prefix_costs_the_full_cube_and_a_block() {
        use morps_core::sym::{Counted, Counting};
        let mut rng = SplitMix(0x900B);
        let per_power = |na: usize, np: usize, n: usize, rng: &mut SplitMix| -> usize {
            let pairs: Vec<(Counted, Counted)> = (0..na).map(|_| rng.f128()).map(|a| (Counted(a), Counted(F128::ONE + a))).collect();
            let p: Vec<Counted> = (0..np).map(|_| Counted(rng.f128())).collect();
            let mut pp = PairPrefix::new(&pairs, &p, n);
            pp.advance();
            Counting::reset();
            let _ = pp.at();
            let got = Counting::total();
            assert_eq!(got, Cover::cheapest(n, na, np).cost(na, np), "the price is the count: n = {n}");
            got
        };
        for na in 1..=6usize {
            for np in [na, na + 3] {
                for n in 1..=(1usize << na) {
                    per_power(na, np, n, &mut rng);
                }
            }
        }
        // The fixed point's row cubes, the point as long. At ν = 6, 32
        // rows are the 5-cube and its two tails; 31, 30 and 33 one block
        // more each, 29 two — where the digit walk spent several products
        // a bit. At ν = 5 the same with no tails.
        let at = |nu: usize, n: usize, rng: &mut SplitMix| per_power(nu, nu, n, rng);
        assert_eq!(at(6, 64, &mut rng), 5, "the whole cube is the product");
        assert_eq!(at(6, 32, &mut rng), 6);
        for n in [31, 30, 33] {
            assert_eq!(at(6, n, &mut rng), 7, "{n} rows at ν = 6");
        }
        assert_eq!(at(6, 29, &mut rng), 8);
        assert_eq!(at(5, 32, &mut rng), 4);
        assert_eq!(at(5, 31, &mut rng), 5);
        assert_eq!(at(5, 30, &mut rng), 5);
        assert_eq!(at(5, 29, &mut rng), 6);
    }

    /// `C_i` is the truncated column tensor's MLE; `Ψ(eq(p, ξ))`, the forbidden
    /// shortcut (`docs/zk-lincheck.md` §7.2), differs off the cube.
    #[test]
    fn the_column_factor_is_the_truncated_tensor_and_not_the_shortcut() {
        let mut rng = SplitMix(0x9003);
        let (nu_c, cbits) = (4usize, 2usize);
        let (ctx, _, _, _) = ctx_of(&mut rng, 2, nu_c);
        let p = rand_point(&mut rng, cbits);
        let xi: Vec<F128> = ctx.xi.iter().map(|(a, _)| *a).collect();
        // Σ_{j < 2^{cbits}} eq(ξ, j)·eq(p, j), the direct cube sum over
        // the claim's columns (the rest of the cube carries no weight).
        let want = (0..1usize << cbits).map(|j| morps_core::mle::eq_at(&xi, j as u64) * morps_core::mle::eq_at(&p, j as u64)).fold(F128::ZERO, |a, b| a + b);
        assert_eq!(ctx.col_factor(&p), want);
        // The shortcut at power 1: eq(p, ξ)² twists ξ too, so it is the
        // *second* power's factor at a twisted ξ — not this one.
        let mut sq = p.clone();
        for c in sq.iter_mut() {
            *c = c.square();
        }
        let shortcut = {
            let mut acc = F128::ONE;
            for (pl, xl) in p.iter().zip(xi.iter()) {
                acc *= F128::ONE + *pl + *xl;
            }
            acc.square()
        };
        assert_ne!(ctx.col_factor(&sq), shortcut, "the forbidden shortcut must not hold");
    }

    /// `Ctx` carries the `eq(r'')` outputs as the batching weights, entry 0
    /// replaced by 1, and `κ_i` is `twist`'s.
    #[test]
    fn the_batching_weights_and_kappas_are_what_they_claim() {
        let mut rng = SplitMix(0x9004);
        let (ctx, _, rpp, eq) = ctx_of(&mut rng, 2, 2);
        assert_eq!(ctx.eq_r[0], F128::ONE, "A_0 enters at weight 1");
        assert_eq!(ctx.eq_r[1..], eq[1..]);
        assert_eq!(ctx.eq0_delta, F128::ONE + eq[0]);
        assert_eq!(ctx.r, rpp.to_vec(), "r'' itself, for the pad species");
    }

    /// The pad block's closed form against the direct sum
    /// `Σ_j ω_j·eq(α, x_j)·eq(ξ, c_j)` (`docs/packing-field.md` §3.1),
    /// at every `a` a layout produces and at a column offset `c₀` other than
    /// the block's width.
    #[test]
    fn the_pad_block_closed_form_is_the_direct_sum() {
        let mut rng = SplitMix(0x9008);
        for a in 0..=KAPPA {
            let hi = KAPPA - a;
            let p = 1usize << hi;
            // ν must admit the block's `2^a` rows; ν_c must admit `c₀`
            // plus the block's width, with room above it.
            let nu = (a + 2).max(2);
            for blocks in [1usize, 2, 3] {
                let c0 = blocks * p;
                let nu_c = morps_core::mle::log2_ceil(c0 + p) + 1;
                let (ctx, alpha, rpp, eq) = ctx_of(&mut rng, nu, nu_c);
                let xi: Vec<F128> = ctx.xi.iter().map(|(x, _)| *x).collect();
                let want = (0..PACKING)
                    .map(|j| {
                        let (row, col) = (j & ((1 << a) - 1), c0 + (j >> a));
                        let omega = if j == 0 { F128::ONE } else { eq[j] };
                        omega * morps_core::mle::eq_at(&alpha, row as u64) * morps_core::mle::eq_at(&xi, col as u64)
                    })
                    .fold(F128::ZERO, |s, x| s + x);
                assert_eq!(ctx.pad_block(a, c0), want, "a = {a}, c₀ = {c0}");
                assert!(!want.is_zero(), "not vacuous");
                let _ = rpp;
            }
        }
    }

    /// The rank-1 species through the [`untwisted_duals`] map (`Sq^i(t_i)`)
    /// equals the direct sum over the powers with `κ` from
    /// [`twist::kappa_of`] (`docs/zk-lincheck.md` §7.4), at a real layout, a
    /// ragged row count and a short point. `cart`'s
    /// `the_untwisted_map_and_a_frobenius_chain_are_kappa` pins the matrix;
    /// this pins the wiring, which a transposed or mis-shifted map would fail.
    #[test]
    fn the_rank_one_species_is_the_kappa_sum() {
        let mut rng = SplitMix(0x9009);
        let layout = Layout::plain(10, 4, 6);
        let (nu, nu_c) = (layout.nu(), layout.nu_cols());
        for n_rows in [1usize, 5, 8] {
            for col_bits in [1usize, 2] {
                let (ctx, _, rpp, eq) = ctx_of(&mut rng, nu, nu_c);
                let row_point = rand_point(&mut rng, 3);
                let col_point = rand_point(&mut rng, col_bits);
                let mut w = [F128::ZERO; PACKING];
                for wu in w.iter_mut() {
                    *wu = rng.f128();
                }
                let pow = rng.f128();
                let s = Species {
                    pow,
                    rank1: Some(RankOne { row_point: row_point.clone(), col_point: col_point.clone(), w_slots: w.to_vec(), n_rows }),
                    bits: Vec::new(),
                    fields: Vec::new(),
                    tensors: Vec::new(),
                };
                // Through the oracle, bound natively — what `verify_rows`
                // computes, with `Source::leaf` in place of `eval`.
                let mut calls = 0usize;
                let mut map = |m: &LinearMap, x: &[F128]| {
                    calls += 1;
                    assert_eq!(m.matrix(), Some(morps_artifact::leaf::untwisted_duals_hash()));
                    m.eval(x)
                };
                let got = constraint(&layout, &ctx, &s, &mut map);
                assert_eq!(calls, 1, "one map call per rank-1 species");
                // The sum it replaces: `κ` from the production
                // contraction, the point's orbit walked as before.
                let kappa = twist::kappa_of(&w);
                let e = ctx.effective(&pow);
                let (mut rp, mut cp) = (row_point, col_point);
                let mut want = F128::ZERO;
                for i in 0..D {
                    want += kappa[i] * e[i] * ctx.row_factor(&rp, n_rows) * ctx.col_factor(&cp);
                    for x in rp.iter_mut().chain(cp.iter_mut()) {
                        *x = x.square();
                    }
                }
                assert_eq!(got, want, "n_rows = {n_rows}, cbits = {col_bits}");
                assert!(!want.is_zero(), "not vacuous");
                let _ = (rpp, eq);
            }
        }
    }

    /// `Ψ_w` is the residual weight: for slot weights `pow·c·w`,
    /// `Σ_i κ_i[w]·eq(r'',i)·(pow·c)^{2^i}` is what `residual_weight_fast`
    /// returns.
    #[test]
    fn psi_is_the_residual_weight_of_the_scaled_cell() {
        let mut rng = SplitMix(0x9005);
        let mut rpp = [F128::ZERO; KAPPA];
        for r in rpp.iter_mut() {
            *r = rng.f128();
        }
        let eq = eq_table(&rpp[..]);
        let ctx: Ctx<F128> = Ctx::new(Constants::ring(), &eq, &rpp, &[rng.f128(), rng.f128()], &[rng.f128()]);
        let map = lambda_map(&ctx.eq_r);
        for _ in 0..8 {
            let mut w = [F128::ZERO; PACKING];
            for wu in w.iter_mut() {
                *wu = rng.f128();
            }
            let kappa = twist::kappa_of(&w);
            let (pow, coeff) = (rng.f128(), rng.f128());
            let mut scaled = w;
            for x in scaled.iter_mut() {
                *x *= pow * coeff;
            }
            let want = residual_weight_fast(&map, &scaled);
            // Folded into `L`, as S3 does it.
            let e = ctx.effective(&pow);
            let cp = frobenius(&coeff, D);
            let got = (0..D).fold(F128::ZERO, |a, i| a + e[i] * cp[i] * kappa[i]);
            assert_eq!(got, want);
            // And with the coefficient one, the constant-vector form.
            let mut plain = w;
            for x in plain.iter_mut() {
                *x *= pow;
            }
            assert_eq!(ctx.psi_const(&e, &kappa), residual_weight_fast(&map, &plain));
        }
    }
}
