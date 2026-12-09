//! One interior GKR layer of the Keccak statement (keccak-gkr.tex §6.3,
//! b_H-first order, early termination §6.5): reduce a plain evaluation claim on
//! w_i = m(chi(w_{i-1}) + rc) to one on w_{i-1}.
//!
//! ```text
//! gamma + kappa = sum_b eq(tau_H, b_H) P(s) [w + w2 + w1*w2](b),
//! P = m^T V,   views at element offsets +64 / +128 (ghost words).
//! ```
//!
//! Round order: the nu instance variables first (ell of them through
//! the binary trit phase, the rest through a Gruen/lookahead tail with
//! the unfolded weight eq_suf (x) P), then 6 z-rounds and 3 y-rounds
//! dense, then early termination: the five boolean-x slice values
//! replace the three x-rounds.
//!
//! The phases live beside this module: [`trit`] (the binary DFS over the
//! first `ell` instance variables), `tail` (slack folds, lookahead
//! grids, packed-block plumbing), `witness_layer` (the bottom layer and
//! its two tails), and [`verify`].

use morps_core::F128;
use morps_core::bytetab::{ByteTables, reduce_row5, reduce_word};
use morps_core::channel::{Prover, Sink};
use morps_core::sym::Sinks;
use morps_field::kernels::Acc256;
use morps_field::{ZipEq, eq_table};
use rayon::prelude::*;

use crate::keccak::Lane;
use crate::keccak::layout::{BLOCK_CELLS, LIVE_CELLS, PACKED_BLOCK_WORDS, cell, chi_point, coords_from_bound};
use crate::keccak::msg::{DenseTail, EqTail, Slices, WitDenseTail, WitnessLeaf};
use morps_core::mle::Bound;
use verify::{DeferredLayer, VerifiedLayer};

mod tail;
pub mod trit;
pub mod verify;
mod witness_layer;

pub use witness_layer::{TailClaim, WitnessClaims, prove_witness_layer_restated, restated_weights, witness_round_order};

pub(crate) use tail::*;
pub use tail::{ChiBits, ChiTable, Grouped, InverseStep};
pub(crate) use trit::*;

/// **The claim a layer reduces** (the module note's sum, or the witness
/// layer's over `x_wit`): `tau_h` the `nu` instance coordinates **in binding
/// order** (round `k` consumes `tau_h[k]`, see
/// [`crate::keccak::layout::coords_from_bound`]). Each round folds the top bit of
/// the table's instance index: at a χ layer that index is bit-reversed
/// ([`crate::keccak::layout::chi_position`]), so the rounds bind the instance's
/// low bit first, as `docs/keccak-gkr.tex` states; at the witness
/// layer, whose table is in instance order, its top bit first. `p` the
/// pulled-back weight
/// `P = mᵀV` over the block's cells, and `sigma0` the initial sum
/// (`gamma + kappa` at a χ layer).
#[derive(Clone, Copy, Debug)]
pub struct LayerClaim<'a> {
    /// The instance coordinates, in binding order.
    pub tau_h: &'a [F128],
    /// The weight over the block's cells.
    pub p: &'a [F128],
    /// The initial sum.
    pub sigma0: F128,
}

// --------------------------------------------------------- poly helpers

fn quad_coeffs(v0: F128, v1: F128, vinf: F128) -> [F128; 3] {
    [v0, v0 + v1 + vinf, vinf]
}

/// The round polynomial evaluator, re-exported for `chain.rs` and the
/// benches.
pub(crate) use morps_core::round::poly_eval;

// --------------------------------------------------------- the prover

/// Run one interior-layer sumcheck on `claim` ([`LayerClaim`]). `bits` is
/// the w_{i-1} layer table (`1 << nu` packed blocks, whole or grouped —
/// [`ChiBits`]). Challenges come from `ch`; `ell` is the trit-phase
/// depth. The outgoing
/// point is LSB-first ([`crate::keccak::layout::chi_point`]). `buf` holds
/// the materialized table; its allocation is reused.
///
/// Constant groups (`Groups`) are neither walked nor materialized (one
/// stored template per constant block), and a quad of constant blocks of
/// one template is neither read by the lookahead nor folded; every
/// message equals the plain fold's. A whole table is classified here; a
/// grouped one arrives classified.
pub fn layer_body<K: Sink>(ch: &mut K, buf: &mut ChiTable, bits: ChiBits<'_>, nu: usize, ell: usize, claim: LayerClaim<'_>) -> DeferredLayer {
    assert!(ell <= nu);
    // Phase marks (`morps_core::probe`): names only.
    morps_core::probe::mark("stmt.chi.setup");
    match bits {
        ChiBits::Whole(w) => {
            assert_eq!(w.len(), (1usize << nu) * PACKED_BLOCK_WORDS);
            let groups = Groups::scan(w, nu, ell);
            layer_body_grouped(ch, buf, Grouped { bits: w, groups: &groups, step: None }, claim)
        }
        ChiBits::Grouped(g) => {
            assert_eq!((g.groups.nu, g.groups.ell), (nu, ell), "the grouped table's shape");
            assert_eq!(g.bits.len(), (g.groups.own.len() << ell) * PACKED_BLOCK_WORDS, "the own groups' rows");
            layer_body_grouped(ch, buf, g, claim)
        }
    }
}

/// [`layer_body`] over a given classification of the table's groups —
/// its own, or (in a test) every group its own, the plain fold — running
/// the next layer's `step` inside the trit phase when there is one.
pub(crate) fn layer_body_grouped<K: Sink>(ch: &mut K, buf: &mut ChiTable, grouped: Grouped<'_>, claim: LayerClaim<'_>) -> DeferredLayer {
    let Grouped { bits, groups, step } = grouped;
    let (nu, ell) = (groups.nu, groups.ell);
    let LayerClaim { tau_h, p, sigma0 } = claim;
    assert_eq!(tau_h.len(), nu);
    assert!(ell <= nu);
    // ---- setup (under `stmt.chi.setup`, which `layer_body` opens): P
    // LUTs, suffix eq table.
    buf.pluts.fill(p, Lane::ALL.map(Lane::word).into_iter());
    let pl = &buf.pluts;
    // Indexed by the suffix block (the low nu − ell instance bits);
    // tau_h is in binding order, so its coordinates are the reverse.
    let eq_suf = eq_table(&coords_from_bound(&tau_h[ell..]));

    morps_core::probe::mark("stmt.chi.trit");
    // ---- trit phase: T_ell, then its point-contracted tower.
    let mut towers_p: Vec<Vec<F128>> = Vec::with_capacity(ell);
    {
        towers_p.push(trit_phase(bits, &eq_suf, pl, groups, step, &mut buf.trit));
        // Contract variable j+1 at tau_h[j] (0-indexed):
        // T_j[c] = (1+tau) T_{j+1}[3c] + tau T_{j+1}[3c+1].
        for j in (1..ell).rev() {
            let tau = tau_h[j];
            let prev = towers_p.last().unwrap();
            let mut t = Vec::with_capacity(prev.len() / 3);
            for c in 0..prev.len() / 3 {
                t.push(prev[3 * c] + tau * (prev[3 * c] + prev[3 * c + 1]));
            }
            towers_p.push(t);
        }
        towers_p.reverse(); // towers_p[k-1] = T_k (k trit digits)
    }

    // ---- the ell table rounds. Round k (1-indexed):
    // t_k(u) = sum_c Wq[c] T_k[3c+u].
    morps_core::probe::mark("stmt.chi.cheap_rounds");
    let mut wq_weights = vec![F128::ONE];
    // The sink's walker ([`Sink::eq_rounds`]) runs the rounds and the
    // verifier's recovery; the weights advance by the previous round's
    // challenge as the next opens.
    let (rs_h, sigma) = ch.eq_rounds::<EqTail>("keccak layer", &tau_h[..ell], sigma0, |k0, prev, _| {
        if let Some(r) = prev {
            // Quadratic reconstruction weights phi_u(r).
            let phi = [F128::ONE + r, r, r + r * r];
            let mut next = Vec::with_capacity(wq_weights.len() * 3);
            for &wc in &wq_weights {
                for &f in &phi {
                    next.push(wc * f);
                }
            }
            wq_weights = next;
        }
        let k = k0 + 1;
        let tk = &towers_p[k - 1];
        let mut t_vals = [F128::ZERO; 3];
        for (c, &wc) in wq_weights.iter().enumerate() {
            for u in 0..3 {
                t_vals[u] += wc * tk[3 * c + u];
            }
        }
        // s_k(X) = eq(tau, X) * t(X); the claim tracks t, not s. The
        // constant `q[0]` is the coefficient the wire drops.
        let q = quad_coeffs(t_vals[0], t_vals[1], t_vals[2]);
        (EqTail::new([q[1], q[2]]), Some(q[0]))
    });
    let mut sigma = sigma;
    let mut rs_h = rs_h;

    // ---- materialize + unfolded weight (eq_suf tensor P).
    morps_core::probe::mark("stmt.chi.materialize");
    // Packed materialize: fold the ell bound instance variables out of
    // the bit table, touching only the 40 packed words per block (the
    // pad rows fold_bits would also process are structural zeros), and
    // only the own groups' blocks (a constant group's is its template).
    // Output blocks keep rows y < 5 at the 8-lane row stride, so ghosts
    // and the +64/+128 views survive.
    let table = buf;
    table.materialize(bits, nu, ell, rs_h.as_bound(), groups);
    let p_packed = pack_p(p);

    // ---- remaining instance rounds: Gruen lookahead, 2 per pass, then
    // an odd trailing round, through the sink's walker. A pass's first
    // round computes its grid; its second reads the grid at the first's
    // challenge; the quads fold as the next round opens.
    morps_core::probe::mark("stmt.chi.tail_rounds");
    let m = nu - ell;
    let terms = if m >= 2 { table.template_terms(&p_packed) } else { Vec::new() };
    let mut wdiv = F128::ONE;
    let (mut qg, mut rx) = ([[F128::ZERO; 3]; 3], F128::ZERO);
    let (rs_tail, next) = ch.eq_rounds::<EqTail>("keccak layer", &tau_h[ell..], sigma, |k, prev, sigma| {
        let ax = tau_h[ell + k];
        if k % 2 == 1 {
            // s(Y) = eq(ay, Y) Q(rx, Y). Under the eq-stripped claim the
            // scalar eq(ax, rx) is NOT folded into the wire — the previous
            // round already left sigma = Hx(rx).
            rx = prev.expect("a pass's first challenge");
            let col = |y: usize| poly_eval(&quad_coeffs(qg[0][y], qg[1][y], qg[2][y]), &rx);
            let hy = quad_coeffs(col(0), col(1), col(2));
            return (EqTail::new([hy[1], hy[2]]), Some(hy[0]));
        }
        if let Some(ry) = prev {
            table.fold_quads(rx, ry);
        }
        if k + 1 < m {
            let ay = tau_h[ell + k + 1];
            wdiv *= ((F128::ONE + ax) * (F128::ONE + ay)).invert().expect("point coordinate is 1");
            let scale = wdiv;
            // sigma-recovery of the (1,1) cell needs ax, ay != 0.
            let rec = ax != F128::ZERO && ay != F128::ZERO;
            let (grid, lc) = table.grid(&eq_suf, &p_packed, &terms, rec);
            for x in 0..3 {
                for y in 0..3 {
                    qg[x][y] = scale * grid[x][y];
                }
            }
            qg[0][0] += scale * lc[0];
            qg[0][1] += scale * lc[1];
            qg[1][0] += scale * lc[2];
            if rec {
                // sigma = (1+ax) Hx(0) + ax Hx(1) with Hx(v) =
                // (1+ay) Q(v,0) + ay Q(v,1), all in the scaled domain:
                // solve for Hx(1), then Q(1,1) (its linear part included).
                let hx0 = (F128::ONE + ay) * qg[0][0] + ay * qg[0][1];
                let hx1 = (sigma + (F128::ONE + ax) * hx0) * ax.invert().expect("rec ax != 0");
                qg[1][1] = (hx1 + (F128::ONE + ay) * qg[1][0]) * ay.invert().expect("rec ay != 0");
            } else {
                qg[1][1] += scale * lc[3];
            }
            // s(X) = eq(ax, X) Hx(X).
            let hx = [(F128::ONE + ay) * qg[0][0] + ay * qg[0][1], (F128::ONE + ay) * qg[1][0] + ay * qg[1][1], (F128::ONE + ay) * qg[2][0] + ay * qg[2][1]];
            let hx = quad_coeffs(hx[0], hx[1], hx[2]);
            return (EqTail::new([hx[1], hx[2]]), Some(hx[0]));
        }
        // The odd trailing round, on the last two blocks side by side.
        let folded = table.pair();
        let h = LIVE_CELLS;
        wdiv *= (F128::ONE + ax).invert().expect("point coordinate is 1");
        let scale = wdiv;
        // The odd round always lands on a single packed block, so its
        // weight is just eq_suf[0] * P — computed per cell, never
        // materialized.
        let e0 = eq_suf[0];
        // product grid over X in {0,1,inf} + linear at the two corners;
        // the chi views wrap via the per-x offset tables.
        let mut g = [Acc256::zero(), Acc256::zero(), Acc256::zero()];
        let mut l = [Acc256::zero(), Acc256::zero()];
        for y in 0..5usize {
            for xw in 0..5usize {
                let base = y * 320 + xw * 64;
                let (d1, d2) = (VIEW1_OFF[xw], VIEW2_OFF[xw]);
                for z in 0..64usize {
                    let j = base + z;
                    let pv = p_packed[j];
                    if pv == F128::ZERO {
                        continue;
                    }
                    let w = e0 * pv;
                    let v1 = (j as isize + d1) as usize;
                    let v2 = (j as isize + d2) as usize;
                    let (l0, l1) = (folded[v1], folded[h + v1]);
                    let (r0, r1) = (folded[v2], folded[h + v2]);
                    let wl0 = w * l0;
                    let wl1 = w * l1;
                    g[0].mac(wl0, r0);
                    g[1].mac(wl1, r1);
                    g[2].mac(wl0 + wl1, r0 + r1);
                    l[0].mac(w, folded[j] + folded[v2]);
                    l[1].mac(w, folded[h + j] + folded[h + v2]);
                }
            }
        }
        let q0 = scale * (g[0].reduce() + l[0].reduce());
        let q1 = scale * (g[1].reduce() + l[1].reduce());
        let qi = scale * g[2].reduce();
        let q = quad_coeffs(q0, q1, qi);
        (EqTail::new([q[1], q[2]]), Some(q[0]))
    });
    sigma = next;
    rs_tail.as_bound().iter().for_each(|&r| rs_h.push(r));
    let last = match rs_tail.last() {
        // The odd round's two blocks, rebuilt as it read them, fold at its
        // challenge.
        Some(&r) if m % 2 == 1 => {
            let folded = table.pair();
            fold_half_slack(folded, LIVE_CELLS, r);
            &folded[..LIVE_CELLS]
        }
        Some(&ry) => {
            table.fold_quads(rx, ry);
            table.last()
        }
        None => table.last(),
    };
    // Expand the surviving packed block back to the 4096-cell layout
    // (pad rows zero) so the dense z/y phase runs on the full tensor
    // index space.
    let mut folded = expand_packed_block(last);
    fill_ghosts(&mut folded);

    // ---- dense z (6) and y (3) rounds through the sink's walker, each
    // folding by the previous round's challenge as it opens. P folds
    // alongside the data ([`DenseCube`]).
    morps_core::probe::mark("stmt.chi.dense");
    let mut cube = DenseCube::new(folded, p.to_vec());
    let (rs_dense, next) = ch.sum_rounds::<DenseTail>("keccak layer", 9, sigma, |_, prev, _| {
        if let Some(r) = prev {
            cube.fold(r);
        }
        let mut c = [Acc256::zero(); 4];
        cube.pairs(|lo, hi, step| dense_pair_contrib(&cube.t, &cube.p, lo, hi, step, &mut c));
        let msg = c.map(Acc256::reduce);
        (DenseTail::new([msg[0], msg[2], msg[3]]), Some(msg[1]))
    });
    sigma = next;
    let rs_dense = rs_dense.as_bound();
    cube.fold(rs_dense[8]);
    debug_assert!(cube.y_bound(), "every y variable bound");
    let (folded, pfold) = (&cube.t, &cube.p);

    // ---- early termination: the five boolean-x slices.
    morps_core::probe::mark("stmt.chi.end");
    let slices: [F128; 5] = [folded[0], folded[1], folded[2], folded[3], folded[4]];
    ch.message(Slices::new(slices));
    // Terminal identity (the verifier's check, asserted here too):
    // sigma = sum_c P_x(c) (v_c + v_{c+2} + v_{c+1} v_{c+2}). No
    // eq_nu(tau_H, r_H) prefix — the eq-stripped claim never accrued one.
    let mut bracket = verify::chi_bracket(&slices);
    let term = bracket.iter().zip_eq(&pfold[..5]).fold(F128::ZERO, |t, (b, p)| t + *p * *b);
    morps_core::honest_assert_eq!(term, sigma, "terminal identity");

    // ---- outgoing claim: the sigma_x point, three squeezed coordinates,
    // 3/|F| per layer (docs/hash-function.md §5.1). Top bit first, like
    // every block the rounds emit: x's bit 2 is sx[0]. The same point and
    // closed form the verifier uses, so the two cannot drift.
    let sx = ch.challenges(3);
    let out_claim = crate::keccak::weight::lanes_at(&sx, &slices[..5]);
    // Outgoing point, LSB-first: the binding-order blocks placed by the
    // one layout routine.
    let out_point = chi_point(rs_h.as_bound(), rs_dense, &sx);

    // The deferred claim about `m`: the running claim at the terminal and
    // the bracket over the eight `x` lanes (three ghost zeros).
    bracket.resize(8, F128::ZERO);
    DeferredLayer { layer: VerifiedLayer { out_point, out_claim }, value: sigma, bracket }
}

/// [`prove_layer_in`] with a table of its own: one layer alone, for tests
/// and benches.
#[cfg(any(test, feature = "testing"))]
pub fn prove_layer<S: Sinks>(bits: &[u64], nu: usize, ell: usize, claim: LayerClaim<'_>, ch: &mut Prover<S>) -> DeferredLayer {
    prove_layer_in(&mut ChiTable::default(), ChiBits::Whole(bits), nu, ell, claim, ch)
}

/// Prove one layer on `claim`, sending each message as computed, and
/// materializing into `buf`, so a chain reuses one table allocation across
/// its layers.
pub fn prove_layer_in<S: Sinks>(buf: &mut ChiTable, bits: ChiBits<'_>, nu: usize, ell: usize, claim: LayerClaim<'_>, ch: &mut Prover<S>) -> DeferredLayer {
    ch.run_phase(crate::keccak::msg::LAYER, nu, |k| layer_body(k, buf, bits, nu, ell, claim))
}

/// One paired term of a dense round: P(X) * [A(X) + L(X) R(X)] with
/// X the bound variable, pairs (lo, hi), views at +stride/+2*stride.
#[inline]
fn dense_pair_contrib(folded: &[F128], pfold: &[F128], lo: usize, hi: usize, stride: usize, c: &mut [Acc256; 4]) {
    let (p0, p1) = (pfold[lo], pfold[hi]);
    let pd = p0 + p1;
    let (w0_0, w0_1) = (folded[lo], folded[hi]);
    let (l0, l1) = (folded[lo + stride], folded[hi + stride]);
    let (r0, r1) = (folded[lo + 2 * stride], folded[hi + 2 * stride]);
    let (ld, rd) = (l0 + l1, r0 + r1);
    let a0 = w0_0 + r0;
    let ad = w0_0 + w0_1 + rd;
    // inner(X) = a0 + l0 r0 + X (ad + l0 rd + ld r0) + X^2 (ld rd)
    let i0 = a0 + l0 * r0;
    let i1 = ad + l0 * rd + ld * r0;
    let i2 = ld * rd;
    c[0].mac(p0, i0);
    c[1].mac(p0, i1);
    c[1].mac(pd, i0);
    c[2].mac(p0, i2);
    c[2].mac(pd, i1);
    c[3].mac(pd, i2);
}

/// The collapse is the plain fold, message for message, on χ tables with
/// every kind of pad run (none, mixed, whole groups and quads, all one
/// state, two templates): [`layer_body`] and the same layer with every
/// group its own send the same messages and leave the same outgoing point,
/// claim and deferred terminal, and the claim is the table's MLE at the
/// point. At `ν − ℓ` even and odd, and at `ℓ = 0`.
#[cfg(test)]
mod collapse {
    use super::*;
    use crate::keccak::State;
    use crate::keccak::layout::{BLOCK_WORDS, chi_position, expand_packed_plain, split, to_chi_order};
    use crate::keccak::weight::{rc_offset, v_tensor_masked};
    use crate::keccak::witness::{layer_bits, round_states};
    use morps_core::channel::Prover;
    use morps_core::mle::eval_bits;
    use morps_core::sym::Plain;
    use morps_core::testing::{SplitMix, rand_point_hi_first};
    use morps_hash::batch::RC;

    /// The instances' round states: `real` instances random, the rest
    /// `pad(h)`'s state.
    fn states(nu: usize, real: impl Fn(usize) -> bool, pad: impl Fn(usize) -> u64, seed: u64) -> Vec<Vec<State>> {
        let mut rng = SplitMix(seed);
        (0..1usize << nu)
            .map(|h| {
                let mut a = State::from_lanes([pad(h); 25]);
                if real(h) {
                    a = State::from_lanes(std::array::from_fn(|_| rng.word()));
                }
                round_states(a)
            })
            .collect()
    }

    /// `A_layer` as plain blocks in the χ order, for the claim's value.
    fn plain_chi(states: &[Vec<State>], layer: usize, nu: usize) -> Vec<u64> {
        let mut out = vec![0u64; states.len() * BLOCK_WORDS];
        for (h, st) in states.iter().enumerate() {
            let d = chi_position(h, nu) * BLOCK_WORDS;
            out[d..d + BLOCK_WORDS].copy_from_slice(&expand_packed_plain(st[layer].lanes()));
        }
        out
    }

    fn check(name: &str, nu: usize, ell: usize, states: &[Vec<State>]) {
        let (n, layer) = (nu + 12, 7usize);
        // A constant group is 2^ell consecutive instances of one state.
        let want_constant = ell > 0 && states.chunks(1 << ell).any(|g| g.iter().all(|s| s[0] == g[0][0]));
        let bits = to_chi_order(&layer_bits(states, layer - 1));
        let tau = rand_point_hi_first(0xc011 ^ nu as u64, n);
        let c = split(&tau, nu);
        let tau_h = coords_from_bound(c.instance);
        let v = v_tensor_masked(c.state);
        let sigma0 = eval_bits(&plain_chi(states, layer, nu), n, &tau) + rc_offset(&v, RC[layer - 1]);
        let groups = Groups::scan(&bits, nu, ell);
        assert_eq!(
            groups.templates.is_empty(),
            !want_constant,
            "{name}: constant groups {:?}",
            groups.slots.iter().filter(|s| matches!(s, Slot::Const(_))).count()
        );
        let plain = Groups::every_group_own(nu, ell);
        let run = |g: &Groups| {
            let mut buf = ChiTable::default();
            let mut p = Prover::new(b"collapse", Plain);
            let out = p.run_phase(crate::keccak::msg::LAYER, nu, |k| {
                layer_body_grouped(k, &mut buf, Grouped { bits: &bits, groups: g, step: None }, LayerClaim { tau_h: &tau_h, p: &v, sigma0 })
            });
            (p.log().to_vec(), out, p.into_parts().0.into_state())
        };
        let (a, b) = (run(&groups), run(&plain));
        assert_eq!(a.0, b.0, "{name}: the messages");
        assert_eq!(a.1, b.1, "{name}: the outgoing point, claim and terminal");
        assert_eq!(a.2, b.2, "{name}: the transcript");
        let out = &a.1.layer;
        assert_eq!(out.out_claim, eval_bits(&expand_packed_plain(&bits), n, &out.out_point), "{name}: the claim is the table's MLE");
        // And the table stores each constant block once.
        if want_constant && ell < nu {
            let rs: Vec<F128> = (0..ell as u128).map(|i| F128::from_u128(i + 3)).collect();
            let mut t = ChiTable::default();
            t.materialize(&bits, nu, ell, &rs, &groups);
            assert!(t.resident_cells() < t.blocks() * LIVE_CELLS, "{name}: constant blocks stored once");
        }
    }

    #[test]
    fn the_collapsed_layer_is_the_plain_layer() {
        const PAD: u64 = 0x0123_4567_89ab_cdef;
        for (nu, ell) in [(8usize, 3usize), (9, 3), (8, 2), (7, 0), (6, 6)] {
            let shape = format!("nu={nu} ell={ell}");
            // The fixed point's shape, scaled: a few real runs, pads after.
            let runs = [(0usize, 37usize), (64, 10), (72, 6), (130, 1)];
            let real = |h: usize| runs.iter().any(|&(s, l)| h >= s && h < s + l);
            check(&format!("{shape} runs"), nu, ell, &states(nu, real, |_| PAD, 1));
            check(&format!("{shape} no pads"), nu, ell, &states(nu, |_| true, |_| PAD, 2));
            check(&format!("{shape} one real"), nu, ell, &states(nu, |h| h == 5, |_| PAD, 3));
            check(&format!("{shape} all one state"), nu, ell, &states(nu, |_| false, |_| PAD, 4));
            // Two constant states, alternating by quarter of the axis: the
            // lookahead's quads straddle two templates.
            let two = |h: usize| if (h >> (nu - 2)) & 1 == 0 { PAD } else { !PAD };
            check(&format!("{shape} two states"), nu, ell, &states(nu, |h| h < 3, two, 5));
        }
    }

    /// **A layer's proof does not depend on the pool**: at the deployed
    /// shape (`ν = 11`, `ℓ = 6`), on one thread and on eight, the messages,
    /// the outgoing claim and the transcript are the same. Eight threads cut
    /// the trit walk's own groups into tasks, whose accumulators are merged,
    /// and the χ tail's regions where their work pays ([`morps_field::par`]).
    #[test]
    fn a_layer_is_the_same_on_any_pool() {
        const PAD: u64 = 0x0123_4567_89ab_cdef;
        let (nu, ell, layer) = (11usize, 6usize, 7usize);
        let real = |h: usize| h < 1154;
        let st = states(nu, real, |_| PAD, 6);
        let bits = to_chi_order(&layer_bits(&st, layer - 1));
        let tau = rand_point_hi_first(0xa11 ^ nu as u64, nu + 12);
        let c = split(&tau, nu);
        let tau_h = coords_from_bound(c.instance);
        let v = v_tensor_masked(c.state);
        let sigma0 = eval_bits(&plain_chi(&st, layer, nu), nu + 12, &tau) + rc_offset(&v, RC[layer - 1]);
        let groups = Groups::scan(&bits, nu, ell);
        assert!(groups.own.len() > 8, "enough own groups to cut: {}", groups.own.len());
        let run = || {
            let mut buf = ChiTable::default();
            let mut p = Prover::new(b"pools", Plain);
            let out = p.run_phase(crate::keccak::msg::LAYER, nu, |k| {
                layer_body_grouped(k, &mut buf, Grouped { bits: &bits, groups: &groups, step: None }, LayerClaim { tau_h: &tau_h, p: &v, sigma0 })
            });
            (p.log().to_vec(), out, p.into_parts().0.into_state())
        };
        let on = |t: usize| rayon::ThreadPoolBuilder::new().num_threads(t).build().unwrap().install(run);
        let (a, b) = (on(1), on(8));
        assert_eq!(a.0, b.0, "the messages");
        assert_eq!(a.1, b.1, "the outgoing point, claim and terminal");
        assert_eq!(a.2, b.2, "the transcript");
    }
}
