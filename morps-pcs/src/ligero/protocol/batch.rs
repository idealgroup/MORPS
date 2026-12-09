//! The batch: the mask constraints, the batching coefficients and the walk over every constraint.

use super::*;

/// The fixed zero-valued mask constraints of a non-empty mask region (spec
/// §2): R1′ over the pad block and `ζ`, R2 over `Z₁`, R3 over `Z₂`.
pub(super) const MASK_CONSTRAINTS: usize = 3;

/// The batch's coefficients, one a constraint ([`batch_coefficients`]).
pub(crate) struct Batch<V> {
    /// Application constraint `k`'s, in [`for_each_constraint`] order.
    pub app: Vec<V>,
    /// The mask constraints': R1′, R2, R3, or none without a mask region.
    pub masks: Vec<V>,
}

/// How many batch indices a batch spans: index 0 is R1′'s, application
/// constraints are `1..=n`, R2 and R3 `n + 1` and `n + 2` when the layout
/// has a mask region.
pub fn batch_size(n_app: usize, n_masks: usize) -> usize {
    1 + n_app + n_masks.saturating_sub(1)
}

/// How many mask constraints `layout` appends: three with a mask region,
/// none without.
pub fn mask_count(layout: &Layout) -> usize {
    ConstraintSource::<F128>::len(&MaskConstraints { layout })
}

/// The batch's point `y = (λ, λ², λ⁴, …)`, whose eq table the coefficients
/// are; `pcs.p_hat` takes it as its batch coordinates ([`PHat`]).
pub(crate) fn batch_point<V: Arith>(lambda: &V, n_app: usize, n_masks: usize) -> Vec<V> {
    morps_core::mle::frobenius_chain(lambda, morps_core::mle::log2_ceil(batch_size(n_app, n_masks)))
}

/// The batch's coefficients (`docs/recursion.md` §2.5,
/// `docs/zk-lincheck.md` §2, `docs/packing-field.md` §3.1), read by
/// [`for_each_constraint`], [`verify_row_half`] and the test references.
///
/// Batch index `i ≥ 1` takes `eq(y, bits(i))`, `y = (λ, λ², λ⁴, …)`
/// ([`morps_core::mle::tensor_weights`] at [`batch_point`]): application constraint `k` is
/// index `k + 1`, R2 and R3 `n + 1` and `n + 2`. A parent can then contract
/// `P̂`'s rows with the batch as a point evaluation ([`PHat`]). As
/// monomials `eq(y, bits(i)) = Σ_{S ⊇ i} λ^S` (unitriangular), so every
/// constraint is still forced to zero.
///
/// R1′ (index 0) enters at 1: its pad cells add into the orbit values, and
/// at weight `L` the contribution `(L π_j)^{2^{-j}}` would not factor λ out
/// and could not be cancelled by a `ζ` committed before λ. No index `i ≥ 1`
/// has a constant term, so R1′ is alone on `λ^0`. The staircase theorem
/// needs R2's and R3's weights nonzero (`docs/zk-lincheck.md` §4.4): each is
/// a product of `λ^{2^b}` and `(1 + λ)^{2^b}` factors, so `λ ∉ {0, 1}`.
pub(crate) fn batch_coefficients<V: Arith>(lambda: &V, n_app: usize, n_masks: usize) -> Batch<V> {
    debug_assert!(n_masks == 0 || n_masks == MASK_CONSTRAINTS);
    let w = morps_core::mle::tensor_weights(&batch_point(lambda, n_app, n_masks), batch_size(n_app, n_masks));
    let app = w[1..=n_app].to_vec();
    let masks = match n_masks {
        0 => Vec::new(),
        _ => vec![V::one(), w[n_app + 1].clone(), w[n_app + 2].clone()],
    };
    Batch { app, masks }
}

/// The fixed zero-valued mask constraints (spec §2), derived from the
/// layout and appended after the application constraints by both sides.
/// All three are read cell-whole (`docs/zk-lincheck.md` §2): R1′ names
/// the pad block as orbit cells plus the field cell `ζ`, R2/R3 name their
/// mask-column cells as field cells at coefficient 1. None has a bit weight.
pub(super) struct MaskConstraints<'a> {
    pub(super) layout: &'a Layout,
}

impl<V: Ring> ConstraintSource<V> for MaskConstraints<'_> {
    /// Layout-derived (`docs/pcs-interface.md` §5): an empty mask region
    /// contributes no constraints, and [`for_each_constraint`] runs the same
    /// walk over fewer columns.
    fn len(&self) -> usize {
        if self.layout.masks() { MASK_CONSTRAINTS } else { 0 }
    }
    fn value(&self, _i: usize) -> V {
        V::zero()
    }
    /// None: every mask cell is read whole.
    fn for_each_weight(&self, i: usize, _sink: &mut dyn FnMut(usize, usize, &[F128])) {
        debug_assert!(i < MASK_CONSTRAINTS, "mask constraint {i} does not exist");
    }

    /// The mask constraints' field cells, all at coefficient 1:
    ///
    /// - R1′'s `ζ` (`docs/zk-lincheck.md` §2): the pad cells are uniform and
    ///   `ζ := Σ_{j≥1} π_j^{2^{-j}}`, so R1′ (`Σ_{j≥1} π_j^{2^{-j}} + ζ = 0`) has
    ///   value zero, `V_field = v + Σ_{j≥1} t_j^{2^{-j}}` is padded, and `ζ`
    ///   never enters `t`.
    /// - R2, `Σ_x Z₁(x) = 0`: every support-row cell of `Z₁`.
    /// - R3, `Σ_x g_x·Z₂(x) = 0`: the odd-parity support rows of `Z₂`.
    fn for_each_field_cell(&self, i: usize, sink: &mut dyn FnMut(usize, usize, V)) {
        let l = self.layout;
        match i {
            0 => {
                let (r, c) = l.zeta_cell();
                sink(r, c, V::one());
            }
            1 => {
                for r in 0..l.support_rows() {
                    sink(r, l.z1_col(), V::one());
                }
            }
            2 => {
                for r in (0..l.support_rows()).filter(|&r| super::super::commit::row_parity(r)) {
                    sink(r, l.z2_col(), V::one());
                }
            }
            _ => unreachable!(),
        }
    }

    /// R1′'s pad block: cell `π_j`, `j ≥ 1`, has orbit weight `A_i = [i = j]`
    /// (`docs/packing-field.md` §3.1).
    fn for_each_orbit_cell(&self, i: usize, sink: &mut dyn FnMut(usize, usize, usize)) {
        if i == 0 {
            for j in 1..morps_field::PACKING {
                let (r, c) = self.layout.pad_cell(j);
                sink(r, c, j);
            }
        }
    }

    /// The pad adds straight into the orbit values, `t_j += π_j` for `j ≥ 1`
    /// (`docs/packing-field.md` §3.1). `t` is the 128-entry scratch, whose
    /// entry 0 is dropped unsent. R2, R3 and `ζ` contribute nothing here.
    fn accumulate_orbit(&self, i: usize, pow: F128, get_f: &mut dyn FnMut(usize, usize) -> F128, t: &mut [F128]) {
        if i != 0 {
            return;
        }
        debug_assert_eq!(pow, F128::ONE, "R1′ enters the batch at coefficient 1");
        debug_assert_eq!(t.len(), morps_field::PACKING);
        for (j, tj) in t.iter_mut().enumerate().skip(1) {
            let (r, c) = self.layout.pad_cell(j);
            *tj += get_f(r, c);
        }
    }
}

/// Walk every constraint (application sources, then the layout's mask
/// constraints) with its batching coefficient: application constraint `k`
/// takes `eq(y, k + 1)`, the masks `(1, eq(y, n + 1), eq(y, n + 2))`
/// ([`batch_coefficients`]). Shared by [`orbit_for`] and the tests' dense
/// references.
#[allow(clippy::type_complexity, reason = "a callback sink's signature; an alias would only rename it")]
pub(super) fn for_each_constraint<V: Ring>(
    layout: &Layout,
    sources: &[&dyn ConstraintSource<V>],
    lambda: F128,
    f: &mut dyn FnMut(&dyn ConstraintSource<V>, usize, F128, bool),
) {
    let masks = MaskConstraints { layout };
    let n_app = sources.iter().map(|s| s.len()).sum();
    let batch = batch_coefficients(&lambda, n_app, ConstraintSource::<V>::len(&masks));
    let mut app = batch.app.iter();
    for src in sources {
        for i in 0..src.len() {
            f(*src, i, *app.next().expect("one coefficient a constraint"), false);
        }
    }
    for (i, p) in batch.masks.iter().enumerate() {
        f(&masks, i, *p, true);
    }
}
