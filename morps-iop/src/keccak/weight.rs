//! Weight-side objects of one interior layer (keccak-gkr.tex §4, §6.3):
//! the tensor V from the incoming claim point, the transpose pullback
//! P = m^T V (a 4096-entry table, zero at every invalid cell), and the
//! round-constant offset kappa = <V, m rc> — and the outgoing claim's
//! closed form the verifiers take.
//!
//! Every 4,096-cell table here is the prover's; nothing on a verifying path
//! builds, folds or contracts one (`docs/keccak-gkr.tex` §7): the
//! layers below the output layer defer `P = mᵀV` to the chain's
//! accumulation, and the output layer's weight is a selector's terms,
//! read by one call ([`crate::keccak::region::select::Landed::output_call`]).
//! The tables:
//!
//! - [`pullback`]: `P = mᵀV`, the interior and witness layers' weight;
//! - [`rc_offset`]: `⟨T, rc⟩` over a table `T`: at `T = P` the interior
//!   `κ = ⟨V, m·rc⟩` (the verifier defers it as a column term of the
//!   accumulation, `chain::interior_claim`), at `T = V` the output
//!   layer's offset on the prover (the verifier's is the call's sixth
//!   output);
//! - [`v_tensor`], `v_tensor_masked`: the tables the provers sum over.
//!
//! The verifier's closed form, ordinary domain arithmetic: [`lanes_at`].

use morps_core::F128;
use morps_core::sym::Arith;

use crate::keccak::layout::{BLOCK_CELLS, STATE_VARS, cell, is_live_cell};

/// eq_3(point, y) * eq_3(point, x) * eq_6(point, z) over the 4096 cells
/// of one block, from the 12 state coordinates in slot order
/// (`z (6) ‖ x (3) ‖ y (3)`, LSB-first,
/// [`Coords::state`](crate::keccak::layout::Coords::state)): exactly
/// [`morps_core::mle::eq_table_in`] over the state half of a point.
/// Entries at invalid cells are whatever the tensor gives; V is only paired
/// with tables that vanish there.
pub fn v_tensor<R: Arith>(state: &[R]) -> Vec<R> {
    assert_eq!(state.len(), STATE_VARS, "v_tensor: 12 state coordinates");
    morps_core::mle::eq_table_in(state)
}

/// P = m^T V, `m`'s CART file's transpose ([`crate::keccak::map::matrix`], eq:mrow).
/// P vanishes at all invalid cells.
pub fn pullback(v: &[F128]) -> Vec<F128> {
    assert_eq!(v.len(), BLOCK_CELLS);
    crate::keccak::map::matrix().apply_transpose(v).expect("the cube is the file's")
}

/// The output layer's weight: [`v_tensor`] masked to zero at invalid cells
/// (x >= 5 or y >= 5), where the provers' arrays carry ghost values.
#[cfg(any(test, feature = "testing"))]
pub fn v_tensor_masked<R: Arith>(state: &[R]) -> Vec<R> {
    let mut v = v_tensor(state);
    for c in (0..BLOCK_CELLS).filter(|&c| !is_live_cell(c)) {
        v[c] = R::zero();
    }
    v
}

/// The output layer's offset: <V, rc> with no m-image (eq:topid), as a
/// block dot. rc lives on lane (0,0), a valid cell.
pub fn rc_offset<R: Arith>(v: &[R], rc: u64) -> R {
    let mut acc = R::zero();
    for z in 0..64 {
        if (rc >> z) & 1 == 1 {
            acc = acc.add(&v[cell(0, 0, z)]);
        }
    }
    acc
}

/// True iff the weight vanishes at every invalid cell (x >= 5 or y >= 5),
/// the invariant every claim weight must satisfy (docs/hash-function.md §8 item 7,
/// invariant 3). Asserted in debug builds at the chain entry and the
/// selector batch.
pub fn vanishes_at_invalid(w: &[F128]) -> bool {
    (0..BLOCK_CELLS).all(|c| is_live_cell(c) || w[c] == F128::ZERO)
}

/// <T, bits> for a field table and a bit block. It selects in-domain values
/// by whatever bits it is handed, so bits varying per proof would enter a
/// recorded tape's shape; its callers are provers and tests, over the
/// prover's own tables. (Witness bits reach the IOP through the
/// commitment, `docs/zk-lincheck.md` §1, never through this.)
#[cfg(any(test, feature = "testing"))]
pub fn dot_bits<R: Arith>(t: &[R], block: &[u64]) -> R {
    let mut acc = R::zero();
    for (w, &word) in block.iter().enumerate() {
        if word == 0 {
            continue;
        }
        let base = w * 64;
        let mut m = word;
        while m != 0 {
            let z = m.trailing_zeros() as usize;
            acc = acc.add(&t[base + z]);
            m &= m - 1;
        }
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keccak::layout::{expand_packed_plain, state_to_block};
    use crate::keccak::witness::{m_state, random_states};

    /// <m^T V, A> == <V, m A> against the reference m on random data --
    /// pins every index/rotation convention in `pullback`.
    #[test]
    fn pullback_is_adjoint() {
        let states = random_states(3, 7);
        let point = morps_core::testing::rand_point_hi_first(99, 12);
        let v = v_tensor(&point);
        let p = pullback(&v);
        // P vanishes on invalid cells.
        assert!(vanishes_at_invalid(&p));
        // Ghost words must be dropped when dotting against a full
        // tensor (V is nonzero at invalid cells; P is not).
        for st in &states {
            let a = st[0];
            let lhs = dot_bits(&p, &state_to_block(&a));
            let rhs = dot_bits(&v, &expand_packed_plain(m_state(&a).lanes()));
            assert_eq!(lhs, rhs);
        }
    }
}

// ------------------------------------------- the outgoing claim, closed

/// A layer's outgoing claim in closed form: the five real `x` lanes `v`
/// folded at the `x` point, `ṽ(point)` of the lane vector padded to eight
/// with ghost zeros. The three coordinates arrive in binding order, top bit first, so the point is their reverse
/// ([`coords_from_bound`](crate::keccak::layout::coords_from_bound)). Six
/// multiplications.
pub fn lanes_at<R: Arith>(sx: &[R], v: &[R]) -> R {
    assert_eq!(sx.len(), 3, "lanes_at: three x challenges in binding order");
    assert_eq!(v.len(), 5, "lanes_at: the five real lanes");
    // Binding order is top bit first, so lane bit `k` reads `sx[2 - k]`.
    let (p0, p1, p2) = (&sx[2], &sx[1], &sx[0]);
    // `f(0) + p·(f(0) + f(1))`: the fold of one pair at `p`, in char 2.
    let fold = |lo: &R, hi: &R, p: &R| lo.add(&p.mul(&lo.add(hi)));
    let w0 = fold(&v[0], &v[1], p0);
    let w1 = fold(&v[2], &v[3], p0);
    let w2 = v[4].add(&p0.mul(&v[4]));
    let u0 = fold(&w0, &w1, p1);
    let u1 = w2.add(&p1.mul(&w2));
    fold(&u0, &u1, p2)
}

#[cfg(test)]
mod closed_form_tests {
    use super::*;
    use morps_core::testing::SplitMix;

    /// `lanes_at` is the lanes contracted with `core.eq_table`'s `eval` over
    /// the same reversal, on random challenge triples and lanes.
    #[test]
    fn the_lane_fold_is_the_eq_table_the_leaf_built() {
        let mut rng = SplitMix(0x1A5E0E9);
        for _ in 0..64 {
            let sx: Vec<F128> = (0..3).map(|_| rng.f128()).collect();
            let v: Vec<F128> = (0..5).map(|_| rng.f128()).collect();
            let want = morps_field::eq_table(&crate::keccak::layout::coords_from_bound(&sx));
            assert_eq!(want.len(), 8, "three coordinates, eight entries");
            let dot = (0..5).fold(F128::ZERO, |acc, c| acc + want[c] * v[c]);
            assert_eq!(lanes_at(&sx, &v), dot, "the five real lanes, contracted");
        }
    }
}
