//! The witness layer (keccak-gkr.tex 6.4): the eq-stripped kernel — the
//! instance phase and the dense rounds — and the one witness tail around
//! it, which binds all `nu + 12` coordinates, sends every round dense and
//! lands on one leaf, with whatever claims are restated into it (none, for
//! a bare chain), on the shared phased walker (`Prover::phased_sum_rounds`).
//!
//! Not to be confused with `crate::keccak::witness`, which generates witness
//! tables.
//!
//! The layer is linear (no shifted views), so its instance phase is a
//! binary DFS rather than a trit one and its rounds are degree 2; the
//! table LUTs, slack folds and block plumbing are the χ layer's.

use super::*;
use morps_field::ZipEq;

/// The witness layer's instance phase: `ν` rounds over `b_H`,
/// `eq(τ_H)`-weighted, `P` pulled back over the cells. The summand is
/// linear in the instance bits once `eq` is stripped, so the instance axis
/// is one vector `S(h) = Σ_cell P(cell)·x(h, cell)` (`2^ν` entries, each
/// the lanes against byte tables of `P`, a pad's zero state zero), and every round's
/// coefficient comes off its towers in `O(2^ν)`. Then `x̃_wit(r_H, ·)` in
/// one pass over the bits ([`fold_instances`]).
struct Instances {
    /// `S` contracted at `τ` below each round's bit, one table a round.
    towers: Vec<Vec<F128>>,
    /// `eq(r_H, ·)` over the bits bound before the round's.
    wl: Vec<F128>,
    /// The instance rounds' challenges, in binding order.
    rs: Bound<F128>,
}

impl Instances {
    fn new(bits: &[u64], nu: usize, tau_h: &[F128], p: &[F128]) -> Self {
        assert_eq!(bits.len(), (1usize << nu) * PACKED_BLOCK_WORDS);
        assert_eq!(tau_h.len(), nu);
        // ---- S(h) for every instance: `P` against each instance's lanes
        // (`morps_core::bytetab::contract_lanes`), a pad's zero state zero.
        let acc = morps_core::bytetab::contract_lanes(&ByteTables::new(p, Lane::ALL.map(Lane::word).into_iter()), bits, &[0; PACKED_BLOCK_WORDS]);
        // point-contracted tower: L_j[c] = (1+tau) L[2c] + tau L[2c+1].
        // `S` is indexed by the instance, whose top bit is bound first.
        let mut towers: Vec<Vec<F128>> = Vec::with_capacity(nu.max(1));
        towers.push(acc);
        for j in (1..nu).rev() {
            let tau = tau_h[j];
            let prev = towers.last().unwrap();
            let mut t = Vec::with_capacity(prev.len() / 2);
            for c in 0..prev.len() / 2 {
                t.push(prev[2 * c] + tau * (prev[2 * c] + prev[2 * c + 1]));
            }
            towers.push(t);
        }
        towers.reverse();
        Self { towers, wl: vec![F128::ONE], rs: Bound::with_capacity(nu) }
    }

    /// The next round's eq-stripped `(t₀, d)`, `s(X) = eq(τ, X)(t₀ + d·X)`,
    /// the weights first advanced by the previous round's challenge.
    fn round(&mut self) -> (F128, F128) {
        if let Some(&r) = self.rs.last() {
            self.wl = self.wl.iter().flat_map(|&wc| [wc * (F128::ONE + r), wc * r]).collect();
        }
        let lk = &self.towers[self.rs.as_bound().len()];
        let (mut t0, mut t1) = (F128::ZERO, F128::ZERO);
        for (c, &wc) in self.wl.iter().enumerate() {
            t0 += wc * lk[2 * c];
            t1 += wc * lk[2 * c + 1];
        }
        (t0, t0 + t1)
    }

    /// `x_wit(r_H, ·)` over the 4,096 cells, `(y·8 + x)·64 + z`, ghosts
    /// zero, every instance round bound; the towers are freed first.
    fn folded(&mut self, bits: &[u64], nu: usize) -> Vec<F128> {
        self.towers = Vec::new();
        expand_packed_block(&fold_instances(bits, nu, self.rs.as_bound()))
    }
}

/// The witness layer's eq-stripped kernel, by phase: the instance rounds,
/// then the dense rounds z (6), y (3), x (3) over `x_wit(r_H, ·)` and `P`.
enum Kernel {
    Instances(Instances),
    Cells(DenseCube),
}

/// The witness tail's deferred claim about `m` (`docs/keccak-gkr.tex`
/// §6.4): the terminal identity
/// `value = scale · m̃(p, r_s)` is handed to the chain's accumulation with
/// `scale` folded into the claim's column weight. `value` is the running
/// claim less the restated terms; `scale` is built from the sent leaf
/// (times `eq(τ_H, r_H)`, the instance rounds being restated). The map's
/// value is never sent.
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use = "a deferred claim on m: the chain's accumulation must take it"]
pub struct TailClaim<V = F128> {
    /// The claim's value: `scale · m̃(p, r_s)`.
    pub value: V,
    /// The coefficient on `m̃(p, r_s)`.
    pub scale: V,
}

// ------------------------------------------- claims restated into the layer

use crate::keccak::chain::{Landing, MappedLanding};
use crate::keccak::layout::{bound_index, split};
use morps_core::sym::Arith;
use morps_sumcheck::sumcheck::{DensePair, PairSource, fold_pairs, pairs_message};

/// Claims on `x_wit` restated into the witness layer
/// (`docs/matrix-folding.md` §13.10): evaluations `x̃_wit(p_c) = v_c` at
/// points over the layer's `ν + 12` coordinates, LSB-first
/// ([`crate::keccak::layout::point`]). Batched at `λ_c`, they join the summand,
/// `[eq(τ_H)·P₀ + Σ_c λ_c·eq(p_c, ·)]·x_wit`, and land on its one leaf.
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use = "claims on x_wit: the witness layer must restate them"]
pub struct WitnessClaims<V = F128> {
    /// The points, each `ν + 12` coordinates LSB-first.
    pub points: Vec<Vec<V>>,
    /// The claimed values, one per point.
    pub values: Vec<V>,
}

morps_core::map_val!(WitnessClaims { vecs points, vec values });

impl<V> WitnessClaims<V> {
    /// No claims: what a bare chain's witness layer carries.
    pub fn none() -> Self {
        Self { points: Vec::new(), values: Vec::new() }
    }
}

/// A claim's cell coordinates in the cell rounds' order, `x ‖ y ‖ z`:
/// [`bound_index`]'s low twelve bits.
fn cell_point(pt: &[F128], nu: usize) -> Vec<F128> {
    let c = split(pt, nu);
    [c.x, c.y, c.z].concat()
}

/// A claim's cell weight against every instance: entry `h` is
/// `S(h) = Σ_cell eq(p_cell, cell)·x_wit(h, cell)`, each lane's `z` sum by
/// byte tables of `eq(q_z, ·)` ([`reduce_word`]) times its `(x, y)`
/// factor. A zero instance is skipped.
fn lane_contraction(bits: &[u64], nu: usize, pt: &[F128]) -> Vec<F128> {
    let c = split(pt, nu);
    let zb = morps_field::f2map::byte_tables(&eq_table(c.z));
    // Index `x | y << 3`, the point's `x` then `y` coordinates.
    let exy = eq_table(&[c.x, c.y].concat());
    let lane_w = Lane::ALL.map(|l| exy[l.word()]);
    let mut s = vec![F128::ZERO; 1usize << nu];
    s.par_chunks_mut(256).enumerate().for_each(|(k, out)| {
        for (j, o) in out.iter_mut().enumerate() {
            let h = 256 * k + j;
            let lanes = &bits[h * PACKED_BLOCK_WORDS..(h + 1) * PACKED_BLOCK_WORDS];
            let mut acc = Acc256::zero();
            for (&w, &e) in lanes.iter().zip_eq(&lane_w) {
                if w != 0 {
                    acc.mac(e, reduce_word(w, &zb, 0));
                }
            }
            *o = acc.reduce();
        }
    });
    s
}

/// The restated claims' product `Σ_c λ_c·eq(p_c, ·)·x_wit`, in the layer's
/// round order ([`witness_round_order`]), on tables of the instance axis
/// and then of one block.
///
/// Each claim's weight factors as `λ_c·eq(p_c,H, h)·eq(p_c,cell, cell)`,
/// so the `ν` instance rounds are one product per claim over the `2^ν`
/// instances (`λ_c·eq(p_c,H, ·)` against its [`lane_contraction`]). Bound
/// at `r_H` each leaves one scalar, and the twelve cell rounds are one
/// product over the block: the claims' scaled cell weights against
/// `x_wit(r_H, ·)`, the kernel's instance-folded table ([`Instances::folded`]).
struct RestatedProduct {
    /// The claims' cell coordinates, [`cell_point`] order, until the cell
    /// rounds open.
    cells: Vec<Vec<F128>>,
    /// In the instance rounds a claim's `λ_c·eq(p_c,H, ·)` against its
    /// contraction, one pair a claim; in the cell rounds one pair, the
    /// claims' scaled cell weights summed against `x_wit(r_H, ·)`, both in
    /// [`bound_index`] order.
    pairs: Vec<DensePair>,
}

impl RestatedProduct {
    fn new(claims: &WitnessClaims, lambdas: &[F128], bits: &[u64], nu: usize) -> Self {
        let pairs = claims
            .points
            .iter()
            .zip_eq(lambdas)
            .map(|(pt, &l)| {
                let f = eq_table(split(pt, nu).instance).into_iter().map(|e| l * e).collect();
                DensePair::new(f, lane_contraction(bits, nu, pt))
            })
            .collect();
        Self { cells: claims.points.iter().map(|pt| cell_point(pt, nu)).collect(), pairs }
    }

    /// The honest claimed sum.
    fn sum(&self) -> F128 {
        self.pairs.iter().fold(F128::ZERO, |a, d| a + d.sum())
    }

    /// The round's `[c₀, c₂]`.
    fn message(&self) -> [F128; 2] {
        pairs_message(&self.pairs)
    }

    fn fold(&mut self, r: F128) {
        fold_pairs(&mut self.pairs, r)
    }

    /// Into the cell rounds, the instance rounds bound: `folded` is
    /// `x_wit(r_H, ·)` in the kernel's layout ([`Instances::folded`]).
    fn enter_cells(&mut self, folded: &[F128]) {
        let mut g = vec![F128::ZERO; BLOCK_CELLS];
        for (c, &v) in folded[..BLOCK_CELLS].iter().enumerate() {
            let (x, y, z) = crate::keccak::layout::cell_xyz(c);
            g[bound_index(0, x, y, z)] = v;
        }
        let mut f = vec![F128::ZERO; BLOCK_CELLS];
        for (q, d) in std::mem::take(&mut self.cells).iter().zip_eq(&self.pairs) {
            let (scale, contracted) = d.terminal();
            let e = eq_table(q);
            debug_assert_eq!(
                e.iter().zip_eq(&g).fold(F128::ZERO, |a, (&w, &x)| a + w * x),
                contracted,
                "a restated claim's instance contraction is not its cell weight against the kernel's residual"
            );
            for (o, &v) in f.iter_mut().zip_eq(&e) {
                *o += scale * v;
            }
        }
        self.pairs = vec![DensePair::new(f, g)];
    }

    /// The terminal `(weight, x_wit)` at the landing point, after the cell
    /// rounds.
    fn terminal(&self) -> (F128, F128) {
        self.pairs[0].terminal()
    }
}

/// A round of `Σ w·x` over the top bit, `[c₀, c₁, c₂]`: the dense
/// reference the streamed product is tested against.
#[cfg(test)]
fn product_round(w: &[F128], x: &[F128]) -> [F128; 3] {
    let h = w.len() / 2;
    let (w0, w1) = w.split_at(h);
    let (x0, x1) = x.split_at(h);
    let [e0, e2] = morps_sumcheck::sumcheck::pair_sums_par(w0, w1, x0, x1);
    let e1 = w1.iter().zip_eq(x1).fold(F128::ZERO, |a, (&p, &q)| a + p * q);
    // S(1) = c₀ + c₁ + c₂ in characteristic two.
    [e0, e0 + e1 + e2, e2]
}

/// The witness layer's rounds: the kernel's eq-stripped polynomial times
/// `eq(τ_H, r_H)` so far, plus the restated claims' product, as one dense
/// round `[c₀, c₂]` ([`prove_witness_layer_restated`]).
struct Layer<'a> {
    bits: &'a [u64],
    nu: usize,
    tau_h: &'a [F128],
    p: &'a [F128],
    kernel: Kernel,
    /// `eq(τ_H, r_H)` over the instance rounds bound so far.
    scale: F128,
    /// The claims on `x_wit`, one product ([`RestatedProduct`]); without
    /// claims its weight is zero and so are its rounds.
    product: RestatedProduct,
    /// That product's running claim, `Σ w·x` over what is still unbound:
    /// with its message `(c₀, c₂)` it gives the round's `c₁`.
    stream_sigma: F128,
    /// That product's polynomial this round.
    stream: [F128; 3],
}

impl Layer<'_> {
    /// Round `i`'s combined `[c₀, c₁, c₂]`; the kernel enters its dense
    /// rounds at `i = ν`.
    fn round(&mut self, i: usize) -> [F128; 3] {
        if i == self.nu {
            morps_core::probe::mark("stmt.wit.dense");
            let Kernel::Instances(inst) = &mut self.kernel else { unreachable!("the cell rounds open once") };
            let folded = inst.folded(self.bits, self.nu);
            morps_core::probe::mark("stmt.wit.stream");
            self.product.enter_cells(&folded);
            morps_core::probe::mark("stmt.wit.kernel");
            self.kernel = Kernel::Cells(DenseCube::new(folded, self.p.to_vec()));
        }
        let k = match &mut self.kernel {
            Kernel::Instances(inst) => {
                // s(X) = eq(τ, X)(t₀ + d·X), eq(τ, X) = 1 + τ + X.
                let (t0, d) = inst.round();
                let e = F128::ONE + self.tau_h[i];
                [e * t0, e * d + t0, d]
            }
            Kernel::Cells(cube) => {
                let (mut c0, mut c1, mut c2) = (Acc256::zero(), Acc256::zero(), Acc256::zero());
                cube.pairs(|lo, hi, _| {
                    let (p0, pd) = (cube.p[lo], cube.p[lo] + cube.p[hi]);
                    let (f0, fd) = (cube.t[lo], cube.t[lo] + cube.t[hi]);
                    c0.mac(p0, f0);
                    c1.mac(p0, fd);
                    c1.mac(pd, f0);
                    c2.mac(pd, fd);
                });
                [c0.reduce(), c1.reduce(), c2.reduce()]
            }
        };
        // Phase marks (`morps_core::probe`), names only: the streamed
        // `x_wit` product is timed apart from the kernel, round by round.
        // Its `(c₀, c₂)` and running claim σ give the quadratic: in
        // characteristic two `c₁ = σ + c₂` ([`product_round`]).
        morps_core::probe::mark("stmt.wit.stream");
        let [s0, s2] = self.product.message();
        self.stream = [s0, self.stream_sigma + s2, s2];
        morps_core::probe::mark("stmt.wit.kernel");
        std::array::from_fn(|j| self.scale * k[j] + self.stream[j])
    }

    /// Bind round `i` at `r`: an instance round's eq factor moves into the
    /// scale, a cell round folds the cube, and the product folds.
    fn bind(&mut self, i: usize, r: F128) {
        match &mut self.kernel {
            Kernel::Instances(inst) => {
                self.scale *= F128::ONE + self.tau_h[i] + r;
                inst.rs.push(r);
            }
            Kernel::Cells(cube) => cube.fold(r),
        }
        morps_core::probe::mark("stmt.wit.stream");
        let s = self.stream;
        self.stream_sigma = s[0] + r * (s[1] + r * s[2]);
        self.product.fold(r);
        morps_core::probe::mark("stmt.wit.kernel");
    }
}

/// The row coordinate the witness layer binds at each round, over
/// `x_wit`'s index (`z ‖ x ‖ y ‖ instance`, LSB-first): the instance block,
/// then `z`, `y`, `x`, each top bit first. A claim riding the layer is
/// built in this order ([`morps_sumcheck::fold::in_host_order`]).
pub fn witness_round_order(nu: usize) -> Vec<usize> {
    let mut o: Vec<usize> = (0..nu).map(|i| 12 + nu - 1 - i).collect();
    o.extend((0..6).rev());
    o.extend((9..12).rev());
    o.extend((6..9).rev());
    o
}

/// The restated batch's weights, one per restated claim, at the point `y`
/// of `ℓ = ⌈log₂(n + 1)⌉` squeezed coordinates: entries `1..=n` of
/// [`morps_core::mle::tensor_weights`]`(y, n + 1)`. Slot `0` is the
/// layer's incoming claim `σ₀`, which keeps weight `1` (the map term's
/// scale) rather than `eq(y, 0)`.
///
/// Sound because `Σ_B eq(y, B) = 1`: `{1} ∪ {eq(y, B) : 1 ≤ B ≤ n}` is
/// still a basis of the multilinear polynomials in `y`, so the batch of
/// errors is nonzero when any error is, error `ℓ/|F|`. Prover and verifier
/// both take the weights from here; nothing is squeezed when `n = 0`.
pub fn restated_weights<R: Arith>(y: &[R], n: usize) -> Vec<R> {
    let mut w = morps_core::mle::tensor_weights(y, n + 1);
    w.remove(0);
    w
}

/// The witness layer, the one witness tail: the eq-stripped kernel on
/// `claim` ([`LayerClaim`]) with claims on `x_wit` restated into it (`docs/matrix-folding.md` §13.10) and
/// `riders` aboard its rounds — both possibly empty. Draws the batch's `λ`
/// first ([`restated_weights`]; nothing when nothing is restated), then
/// runs `ν + 12` dense rounds, each a phase with the riders' scalars after
/// it, and sends the leaf. Returns the landing and the tail's deferred
/// claim about `m`, as the verifier does ([`MappedLanding`]):
/// `scale = eq(τ_H, r_H)·leaf`, `value = scale · m̃(p, r_s)`.
pub fn prove_witness_layer_restated<S: Sinks>(
    bits: &[u64],
    nu: usize,
    claim: LayerClaim<'_>,
    claims: &WitnessClaims,
    riders: &mut [morps_sumcheck::fold::Rider],
    ch: &mut Prover<S>,
) -> MappedLanding<F128> {
    let LayerClaim { tau_h, p, sigma0 } = claim;
    let n = nu + 12;
    assert_eq!(claims.points.len(), claims.values.len());
    assert!(claims.points.iter().all(|pt| pt.len() == n), "a restated claim's point is not over x_wit");
    // Phase marks (`morps_core::probe`): names only.
    morps_core::probe::mark("stmt.wit.lambdas");
    let k = claims.points.len();
    let lambdas = restated_weights(&ch.challenges(morps_core::mle::log2_ceil(k + 1)), k);
    // `Σ_c λ_c·v_c`: the streamed product's sum, which the restated
    // claims' values state — the prover's own, so it holds them.
    let restated = claims.values.iter().zip_eq(&lambdas).fold(F128::ZERO, |a, (&v, &l)| a + l * v);
    let batched = sigma0 + restated;
    // The claims on `x_wit` share its table under one weight, a sum of
    // eq tensors, against the packed bits ([`RestatedProduct`]).
    morps_core::probe::mark("stmt.wit.bits");
    let product = RestatedProduct::new(claims, &lambdas, bits, nu);
    // The pass over the whole product the sum would be is the claims'
    // values again: checked, not recomputed.
    morps_core::honest_assert_eq!(product.sum(), restated, "the restated claims' values are the product's sum");
    morps_core::probe::mark("stmt.wit.instance");
    let kernel = Kernel::Instances(Instances::new(bits, nu, tau_h, p));
    let mut layer = Layer { bits, nu, tau_h, p, kernel, scale: F128::ONE, product, stream_sigma: restated, stream: [F128::ZERO; 3] };
    // Each round one phase, the riders' scalars after it, then the
    // challenge ([`morps_sumcheck::fold::ride`]).
    let (rs, sigma) = ch.phased_sum_rounds(
        "restated witness layer",
        (crate::keccak::msg::WITNESS_ROUND, 1),
        n,
        batched,
        &mut layer,
        |l, i, _, _| {
            let c = l.round(i);
            (WitDenseTail::new([c[0], c[2]]), Some(c[1]))
        },
        |ch, l, i| {
            let r = morps_sumcheck::fold::ride(riders, ch);
            l.bind(i, r);
            r
        },
    );
    let Kernel::Cells(cube) = &layer.kernel else { unreachable!("every cell round bound") };
    let (leaf, map) = (cube.t[0], cube.p[0]);
    let (weight, x) = layer.product.terminal();
    debug_assert_eq!(x, leaf, "witness leaf is not x_wit at the point");
    morps_core::honest_assert_eq!((layer.scale * map + weight) * leaf, sigma, "witness terminal");
    // The weight at the landing, `P̃₀(r_s) = m̃(p, r_s)`, is never sent:
    // like a χ layer's, the terminal is deferred into a claim about `m`
    // the chain's accumulation carries (`TailClaim`), so only the leaf
    // goes out.
    ch.run_phase(crate::keccak::msg::WITNESS_LEAF, 0, |k| {
        k.message(WitnessLeaf::new([leaf]));
    });
    morps_core::probe::mark("stmt.wit.end");
    // `layer.scale` is `eq(τ_H, r_H)` over the instance rounds, the factor
    // the eq-stripped kernel left out and this layer's terminal puts back.
    let scale = layer.scale * leaf;
    let landing = Landing { point: crate::keccak::layout::witness_point(rs.as_bound(), nu), leaf };
    MappedLanding { landing, tail: TailClaim { value: scale * map, scale } }
}

#[cfg(test)]
mod tests {
    use super::*;
    use morps_core::mle::fold_top;
    use morps_core::testing::SplitMix;

    /// The dense reference: `x_wit` as one F128 per index, in [`bound_index`]
    /// order.
    fn x_table(bits: &[u64], nu: usize) -> Vec<F128> {
        let mut t = vec![F128::ZERO; 1usize << (nu + 12)];
        for (h, blk) in t.chunks_mut(BLOCK_CELLS).enumerate() {
            let words = &bits[h * PACKED_BLOCK_WORDS..(h + 1) * PACKED_BLOCK_WORDS];
            for l in Lane::ALL {
                for z in 0..64 {
                    if (words[l.index()] >> z) & 1 == 1 {
                        blk[bound_index(0, l.x(), l.y(), z)] = F128::ONE;
                    }
                }
            }
        }
        t
    }

    /// The dense reference weight: `Σ_c λ_c·eq(p_c, ·)` entry by entry,
    /// each index's `eq` from the point directly (coordinates LSB-first:
    /// `z ‖ x ‖ y ‖ instance`), placed at its [`bound_index`].
    fn dense_weight(claims: &WitnessClaims, lambdas: &[F128], nu: usize) -> Vec<F128> {
        let mut t = vec![F128::ZERO; 1usize << (nu + 12)];
        for (pt, &l) in claims.points.iter().zip(lambdas) {
            let e = eq_table(pt);
            for h in 0..1usize << nu {
                for y in 0..8 {
                    for x in 0..8 {
                        for z in 0..64 {
                            let lsb = z | (x << 6) | (y << 9) | (h << 12);
                            t[bound_index(h, x, y, z)] += l * e[lsb];
                        }
                    }
                }
            }
        }
        t
    }

    /// Zero instances and zero strips are the dense sum: the instance phase
    /// over a witness with zero instances (whole runs of 64 at `ν ≥ 8`) and a
    /// zero lane row, against the sum computed entry by entry — each round's
    /// eq-stripped coefficient, the folded column at the rounds' point, and
    /// the stripped claim it ends on. Below six instance bits the last pass
    /// folds a run shorter than 64.
    #[test]
    fn zero_instances_fold_as_the_dense_sum() {
        let mut seed = SplitMix(0x2E80_1A7E);
        for nu in [0usize, 3, 6, 7, 8, 9] {
            let n_inst = 1usize << nu;
            let mut bits: Vec<u64> = (0..n_inst * PACKED_BLOCK_WORDS).map(|_| seed.word()).collect();
            for h in (3 * n_inst / 4..n_inst).chain([0, 5]).filter(|&h| h < n_inst && nu > 0) {
                bits[h * PACKED_BLOCK_WORDS..(h + 1) * PACKED_BLOCK_WORDS].fill(0);
            }
            if n_inst > 9 {
                bits[9 * PACKED_BLOCK_WORDS + 10..9 * PACKED_BLOCK_WORDS + 15].fill(0);
            }
            let p: Vec<F128> = (0..BLOCK_CELLS).map(|_| seed.f128()).collect();
            let tau_h: Vec<F128> = (0..nu).map(|_| seed.f128()).collect();
            let tau: Vec<F128> = tau_h.iter().rev().copied().collect();
            let bit = |h: usize, l: Lane, z: usize| (bits[h * PACKED_BLOCK_WORDS + l.index()] >> z) & 1 == 1;
            let real = || Lane::ALL.into_iter().flat_map(|l| (0..64usize).map(move |z| (l, z)));
            let s_of = |h: usize| real().filter(|&(l, z)| bit(h, l, z)).fold(F128::ZERO, |b, (l, z)| b + p[l.cell(z)]);
            let s: Vec<F128> = (0..n_inst).map(s_of).collect();
            let e = eq_table(&tau);
            let sigma0 = (0..n_inst).fold(F128::ZERO, |a, h| a + e[h] * s[h]);
            // Each round's `(t₀, d)` against a fresh challenge, the
            // stripped claim advanced as the verifier's recovery would.
            let (mut draw, mut sigma, mut ds) = (SplitMix(nu as u64), sigma0, Vec::new());
            let mut inst = Instances::new(&bits, nu, &tau_h, &p);
            for &tau in &tau_h {
                let (t0, d) = inst.round();
                assert_eq!(t0 + tau * d, sigma, "the round's sum is the claim, ν = {nu}");
                let r = draw.f128();
                sigma = t0 + d * r;
                ds.push(d);
                inst.rs.push(r);
            }
            let folded = inst.folded(&bits, nu);
            let bound = inst.rs.as_bound().to_vec();
            let r = inst.rs.into_point_top_first();
            // Each round's coefficient, densely: `S` folded at the rounds
            // before it (top bit first), its two halves weighed by the eq
            // of the bits below.
            let mut t = s.clone();
            for (k, &rk) in bound.iter().enumerate() {
                let half = t.len() / 2;
                let below = eq_table(&coords_from_bound(&tau_h[k + 1..]));
                let l = |side: &[F128]| side.iter().zip(&below).fold(F128::ZERO, |a, (&v, &w)| a + w * v);
                assert_eq!(ds[k], l(&t[..half]) + l(&t[half..]), "round {k}'s coefficient, ν = {nu}");
                t = (0..half).map(|i| t[i] + rk * (t[i] + t[half + i])).collect();
            }
            assert_eq!(ds.len(), nu, "one instance round a variable");
            let mut want = F128::ZERO;
            for (l, z) in real() {
                let col: Vec<F128> = (0..n_inst).map(|h| if bit(h, l, z) { F128::ONE } else { F128::ZERO }).collect();
                let c = l.cell(z);
                assert_eq!(folded[c], morps_core::mle::eval_mle(&col, &r), "cell ({l:?}, {z}), ν = {nu}");
                want += p[c] * folded[c];
            }
            assert!((0..BLOCK_CELLS).all(|c| crate::keccak::layout::is_live_cell(c) || folded[c] == F128::ZERO), "the ghost cells are zero, ν = {nu}");
            assert_eq!(sigma, want, "the stripped claim, ν = {nu}");
        }
    }

    /// The restated product against the dense tables, round by round: the
    /// message mapping `[c₀, σ + c₂, c₂]` reproduces [`product_round`] over
    /// the whole cube through the instance rounds, the switch to the cell
    /// rounds and the cell rounds, and the terminals agree; with one claim and
    /// with three, on a witness with zero instances and a zero lane.
    #[test]
    fn the_restated_witness_layer_product_matches_the_dense_one() {
        let mut seed = SplitMix(0x5EED_3A7E);
        for (nu, n_claims) in [(0usize, 3usize), (1, 3), (3, 3), (1, 1), (3, 1), (9, 1)] {
            let n = nu + 12;
            let mut bits: Vec<u64> = (0..(1usize << nu) * PACKED_BLOCK_WORDS).map(|_| seed.word()).collect();
            if nu >= 3 {
                bits[..PACKED_BLOCK_WORDS].fill(0);
                bits[5 * PACKED_BLOCK_WORDS + 7] = 0;
            }
            let claims = WitnessClaims { points: (0..n_claims).map(|_| (0..n).map(|_| seed.f128()).collect()).collect(), values: vec![F128::ZERO; n_claims] };
            let lambdas: Vec<F128> = (0..n_claims).map(|_| seed.f128()).collect();

            let mut w = dense_weight(&claims, &lambdas, nu);
            let mut x = x_table(&bits, nu);
            let mut sp = RestatedProduct::new(&claims, &lambdas, &bits, nu);
            let mut sigma = sp.sum();
            assert_eq!(sigma, w.iter().zip(&x).fold(F128::ZERO, |a, (&p, &q)| a + p * q), "the product's sum (ν={nu})");
            for round in 0..n {
                if round == nu {
                    // The kernel's residual, `x_wit(r_H, ·)`, in its layout.
                    let mut folded = vec![F128::ZERO; BLOCK_CELLS];
                    for y in 0..8 {
                        for xx in 0..8 {
                            for z in 0..64 {
                                folded[(y * 8 + xx) * 64 + z] = x[bound_index(0, xx, y, z)];
                            }
                        }
                    }
                    sp.enter_cells(&folded);
                }
                let [c0, c2] = sp.message();
                let sq = [c0, sigma + c2, c2];
                assert_eq!(sq, product_round(&w, &x), "round {round} (ν={nu})");
                let r = seed.f128();
                sigma = sq[0] + r * (sq[1] + r * sq[2]);
                sp.fold(r);
                fold_top(&mut w, r);
                fold_top(&mut x, r);
            }
            assert_eq!(sp.terminal(), (w[0], x[0]), "terminals (ν={nu})");
            assert_eq!(w[0] * x[0], sigma, "the last claim is the product of the terminals (ν={nu})");
        }
    }
}
