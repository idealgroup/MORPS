//! Reference implementations the opening's tests pin the production paths
//! against: the dense batch (cell-keyed slot weights, orbit cells), the
//! orbit message from materialized cells, the twist identity's closed forms
//! (`docs/zk-lincheck.md` §7), and the dense terminal weight vector
//! `W̃′_j(α)` with its contraction `μ̃(ξ)` at `Native`
//! (`docs/zk-lincheck.md` §7.3). Each takes a different route to its
//! production counterpart's number; only tests call them.

use super::super::fast::{lambda_map, residual_weight_fast};
use super::super::layout::Layout;
use super::super::{mu, twist};
use super::{Batch, ConstraintSource, MaskConstraints, StatementSlots, batch_coefficients, batch_point, for_each_constraint, mask_count, mu_species, p_hat};
use morps_core::mle::{eq_table_bound_order, frobenius_chain};
use morps_core::sym::{Arith, Constants, Leaf, LinearMap, Ring};
use morps_field::{F128, eq_table};

/// One committed cell with its batched slot weights `W(cell, ·)`. The
/// protocol streams weights through [`ConstraintSource`] instead.
pub(crate) struct WeightedCell {
    pub f: F128,
    /// `width` slot weights.
    pub w_slots: Vec<F128>,
}

/// The ring-switch message in orbit form,
///
/// ```text
/// t_i = Σ_cells f·A_i(cell),       A_i(cell) = Σ_u β_u^∨·W(cell,u)^{2^i}
/// ```
///
/// (`docs/packing-field.md` §3), one [`twist::kappa_of`] per weighted cell: the
/// reference for [`ConstraintSource::accumulate_orbit`].
pub(crate) fn orbit_values<'a>(width: usize, cells: impl IntoIterator<Item = &'a WeightedCell>) -> Vec<F128> {
    let mut t = vec![F128::ZERO; width];
    for cell in cells {
        let a = twist::kappa_of(&cell.w_slots);
        for (ti, ai) in t.iter_mut().zip(a.iter()) {
            *ti += cell.f * *ai;
        }
    }
    t
}

/// The residual cell weight `W′(cell) = Σ_i eq(r'',i)·A_i(cell)`
/// (`docs/packing-field.md` §3), the reference for
/// [`super::super::fast::residual_weight_fast`].
pub(crate) fn residual_weight(w_slots: &[F128], eq: &[F128]) -> F128 {
    let a = twist::kappa_of(w_slots);
    let mut acc = F128::ZERO;
    for (e, ai) in eq.iter().zip(a.iter()) {
        acc += *e * *ai;
    }
    acc
}

/// The linearized coefficients `c_i = κ_i[w]·eq(r'', i)` (Lemma T1 in orbit
/// form), `eq_r` being [`eq_table`]`(r'')`.
pub(crate) fn coefficients(kappa: &[F128], eq_r: &[F128]) -> Vec<F128> {
    debug_assert_eq!(kappa.len(), eq_r.len());
    kappa.iter().zip(eq_r.iter()).map(|(k, e)| *k * *e).collect()
}

/// The row's effective coefficients `c̄_i = c_i·λ^(a·2^i)` for a row
/// batched with power `λ^a` (pass `lambda_a = λ^a`): the squaring chain
/// of §7.1.
pub(crate) fn effective(coeffs: &[F128], lambda_a: F128) -> Vec<F128> {
    let lam = frobenius_chain(&lambda_a, coeffs.len());
    coeffs.iter().zip(lam.iter()).map(|(c, l)| *c * *l).collect()
}

/// The column side of the twist identity's terminal, dense over the column
/// cube: `out[c] = Σ_{i<D} scale_i·eq(p^(i), c)` for every `c < 2^|p|`,
/// `p^(i)` the Frobenius orbit of the column point (`docs/zk-lincheck.md`
/// §7.3). One multiplication per (power, column): each twisted table is
/// built by folding coordinates onto the table so far, seeded with
/// `scale_i`. The powers run in parallel with per-worker accumulators (XOR
/// merge); bit-identical to the per-index loop
/// (`orbit_column_weights_ports_the_per_index_loop`).
pub(crate) fn orbit_column_weights(p: &[F128], scale: &[F128]) -> Vec<F128> {
    use rayon::prelude::*;

    let d = scale.len();
    let cols = 1usize << p.len();
    // The orbit of the column point, laid out flat: `D·|p|` squarings,
    // once, so the parallel dimension carries no chain dependency.
    let width = p.len();
    let mut orbit = vec![F128::ZERO; d * width];
    let mut cur = p.to_vec();
    for i in 0..d {
        orbit[i * width..(i + 1) * width].copy_from_slice(&cur);
        for cl in cur.iter_mut() {
            *cl = cl.square();
        }
    }

    (0..d)
        .into_par_iter()
        .fold(
            || (vec![F128::ZERO; cols], vec![F128::ZERO; cols]),
            |(mut acc, mut tab), i| {
                let s = scale[i];
                if !s.is_zero() {
                    // `tab[c] = s·eq(p^(i), c)`, one multiply per entry:
                    // fold coordinate `l` onto the half-table built so
                    // far, `hi = tab·p_l` and `lo = tab + hi` (which is
                    // `tab·(1 + p_l)`).
                    tab[0] = s;
                    let mut size = 1usize;
                    for &pl in &orbit[i * width..(i + 1) * width] {
                        for c in 0..size {
                            let low = tab[c];
                            let high = low * pl;
                            tab[c | size] = high;
                            tab[c] = low + high;
                        }
                        size <<= 1;
                    }
                    for (a, t) in acc.iter_mut().zip(tab.iter()) {
                        *a += *t;
                    }
                }
                (acc, tab)
            },
        )
        .map(|(acc, _)| acc)
        .reduce(
            || vec![F128::ZERO; cols],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x += y;
                }
                a
            },
        )
}

/// Lemma T2 for ragged rows: per Frobenius power `i`, the prefix pair sum
/// `Σ_{x < n} eq(α, x)·eq(p^(i), x)` over the `ρ`-bit cube (LSB
/// convention), by the dyadic digit walk (`docs/zk-lincheck.md` §7.3). At
/// `n = 2^ρ` it is `Π_l (1 + α_l + p_l^(2^i))`, one entry a power `i < 128`.
pub(crate) fn orbit_pair_prefix(p: &[F128], alpha: &[F128], n: usize) -> Vec<F128> {
    let rho = p.len();
    debug_assert_eq!(alpha.len(), rho);
    debug_assert!(n <= 1usize << rho);
    let mut cur: Vec<F128> = p.to_vec();
    let mut out = vec![F128::ZERO; morps_field::PACKING];
    for o in out.iter_mut() {
        // Per coordinate: h₀ = (1+α)(1+p), h₁ = α·p, h₀+h₁ = 1+α+p.
        // x < n partitions by the highest bit where x drops below n:
        //   S = Σ_{k: n_k = 1} (Π_{l>k} h_{n_l}[l]) · h₀[k] · (Π_{l<k} (h₀+h₁)[l]).
        if n == 1usize << rho {
            let mut full = F128::ONE;
            for l in 0..rho {
                full *= F128::ONE + alpha[l] + cur[l];
            }
            *o = full;
        } else {
            let mut freepre = vec![F128::ONE; rho + 1];
            for l in 0..rho {
                freepre[l + 1] = freepre[l] * (F128::ONE + alpha[l] + cur[l]);
            }
            let mut s = F128::ZERO;
            let mut suf = F128::ONE;
            for k in (0..rho).rev() {
                let h0 = (F128::ONE + alpha[k]) * (F128::ONE + cur[k]);
                let h1 = alpha[k] * cur[k];
                if (n >> k) & 1 == 1 {
                    s += suf * h0 * freepre[k];
                    suf *= h1;
                } else {
                    suf *= h0;
                }
            }
            *o = s;
        }
        for cl in cur.iter_mut() {
            *cl = cl.square();
        }
    }
    out
}

/// Batched weights `W = Σ_i w_i A_i` (sparse, keyed by cell) and the batched
/// value `v = Σ_i w_i c_i`, mask constraints appended last: the dense form
/// of [`ConstraintSource::for_each_residual_weight`] and
/// [`ConstraintSource::accumulate_orbit`].
pub(crate) fn batch_weights(layout: &Layout, sources: &[&dyn ConstraintSource], lambda: F128) -> (std::collections::BTreeMap<(usize, usize), Vec<F128>>, F128) {
    let mut map: std::collections::BTreeMap<(usize, usize), Vec<F128>> = std::collections::BTreeMap::new();
    let mut v = F128::ZERO;
    for_each_constraint(layout, sources, lambda, &mut |src, i, p, is_mask| {
        v += p * src.value(i);
        src.for_each_weight(i, &mut |row, col, w| {
            // Mask-region isolation (spec §1's rule / D3): application
            // constraints must be supported on the witness region only.
            assert!(is_mask || (row < layout.support_rows() && col < layout.wit_cols), "application constraint touches non-witness cell ({row},{col})");
            // Isolation by alphabet (`docs/packing-field.md` §2): a bit
            // weight belongs to a `P`-row, whoever streams it.
            assert!(row < layout.p_rows(), "bit-weighted species touches L-row {row} (isolation by alphabet)");
            let entry = map.entry((row, col)).or_insert_with(|| vec![F128::ZERO; morps_field::PACKING]);
            for (e, wu) in entry.iter_mut().zip(w.iter()) {
                *e += p * *wu;
            }
        });
    });
    (map, v)
}

/// The batch's orbit cells, densely: cell `(row, col)` ↦ the orbit values it
/// pads (`docs/packing-field.md` §3.1), the species [`batch_weights`] does
/// not see.
pub(crate) fn batch_orbit_cells(layout: &Layout, sources: &[&dyn ConstraintSource], lambda: F128) -> std::collections::BTreeMap<(usize, usize), Vec<usize>> {
    let mut map: std::collections::BTreeMap<(usize, usize), Vec<usize>> = std::collections::BTreeMap::new();
    for_each_constraint(layout, sources, lambda, &mut |src, i, p, is_mask| {
        src.for_each_orbit_cell(i, &mut |row, col, j| {
            assert!(is_mask || (row < layout.support_rows() && col < layout.wit_cols), "application constraint touches non-witness cell ({row},{col})");
            assert_eq!(p, F128::ONE, "an orbit cell's constraint is at coefficient 1");
            map.entry((row, col)).or_default().push(j);
        });
    });
    map
}

/// The dense terminal weight vector `W̃′_j(α)` for every cube column `j`,
/// reaching the number [`mu::mu_at`] contracts by another route: the
/// residual weight through [`super::super::fast::residual_weight_fast`]'s F₂
/// map, the rank-1 rows through the twist identity ([`twist`]). It covers
/// the application constraints' bit half and the mask constraints whole
/// (including `ζ`); [`add_field_species`] adds the application field cells.
pub(crate) struct TwistWeights<'a, V: Ring = F128> {
    pub(crate) layout: &'a Layout,
    pub(crate) sources: &'a [&'a dyn ConstraintSource<V>],
}

impl<V: Ring> TwistWeights<'_, V> {
    /// The vector, from `r'' ‖ α ‖ λ` then every constraint's values in
    /// [`for_each_constraint`] order.
    pub(crate) fn eval(&self, inputs: &[F128]) -> Vec<F128> {
        let layout = self.layout;
        let nu = layout.nu();
        // r'' ‖ α ‖ λ, then every constraint's values in
        // `for_each_constraint` order.
        let n_vals: usize = {
            let mut n = 0;
            for s in self.sources {
                for i in 0..s.len() {
                    n += s.values(i).len();
                }
            }
            let masks = MaskConstraints { layout };
            for i in 0..ConstraintSource::<V>::len(&masks) {
                n += ConstraintSource::<V>::values(&masks, i).len();
            }
            n
        };
        let kappa = morps_field::LOG_PACKING;
        assert_eq!(inputs.len(), kappa + nu + 1 + n_vals, "the dense terminal reference: r'' ‖ α ‖ λ ‖ the constraints' values");
        let rpp = &inputs[..kappa];
        let alphas = &inputs[kappa..kappa + nu];
        let lambda = inputs[kappa + nu];

        let mut eq = eq_table(rpp);
        eq[0] = F128::ONE;
        let eq_map = lambda_map(&eq);
        // eq_table_bound_order takes binding order (alphas[0] ↔ the top row bit);
        // the twist helpers take a point (coordinate k ↔ bit k), which is
        // the challenges reversed.
        let coeffs = eq_table_bound_order(alphas);
        let alpha_lsb: Vec<F128> = alphas.iter().rev().copied().collect();

        // One dense accumulator over the cube columns. The native
        // verifier kept a sparse `BTreeMap` here; dense is the same sum
        // (untouched columns stay zero) and it is what made the leaf a
        // function of its inputs alone, with a count its `param` fixed.
        let mut w = vec![F128::ZERO; layout.cube_cols()];
        let vals = &inputs[kappa + nu + 1..];
        let mut off = 0usize;
        for_each_constraint(layout, self.sources, lambda, &mut |s, i, pow, is_mask| {
            let n = s.values(i).len();
            let v = &vals[off..off + n];
            off += n;
            let mut scatter = false;
            s.for_each_bit_cell(i, &mut |_, _, _, _| scatter = true);
            if let Some(r1) = rank_one_at(s, i, v).filter(|_| !scatter) {
                let n_cols = 1usize << r1.col_point.len();
                assert!(r1.n_rows <= layout.support_rows() && n_cols <= layout.wit_cols, "rank-1 constraint exceeds the witness region");
                let cbar = effective(&coefficients(&twist::kappa_of(&r1.w_slots), &eq), pow);
                // Row side. A claim over a row sub-cube lifts to the ν-cube
                // by extending with Boolean zeros (the subcube lift): the
                // streamed rows all have zero high bits, and eq(0, 0) = 1.
                assert!(r1.n_rows <= 1usize << r1.row_point.len().min(nu), "rank-1 row point inconsistent with the ν-cube");
                // A row point **longer** than ν — the row map's logical
                // row cube (`docs/zk-lincheck.md` §1, "the box is
                // virtual") — has coordinates only zero bits reach: the
                // committed rows are below `2^ν`. They factor out as
                // `Π_{l ≥ ν}(1 + p_l)`, raised to `2^i` at power `i`.
                let tail = r1.row_point.iter().skip(nu).fold(F128::ONE, |t, p| t * (F128::ONE + *p));
                let mut row_pt = r1.row_point.clone();
                row_pt.resize(nu, F128::ZERO);
                let mut r_side = orbit_pair_prefix(&row_pt, &alpha_lsb, r1.n_rows);
                if r1.row_point.len() > nu {
                    let mut t = tail;
                    for r in r_side.iter_mut() {
                        *r *= t;
                        t = t.square();
                    }
                }
                // Column side: the whole twisted column table per
                // Frobenius power, `Σ_i c̄_i·R_i·eq(p_c^(i), ·)`. The `ū`
                // contraction is the caller's, in the domain.
                let mut scale = vec![F128::ZERO; morps_field::PACKING];
                for (s, (cb, r)) in scale.iter_mut().zip(cbar.iter().zip(r_side.iter())) {
                    *s = *cb * *r;
                }
                let cw = orbit_column_weights(&r1.col_point, &scale);
                for (wc, cwc) in w[..n_cols].iter_mut().zip(cw) {
                    *wc += cwc;
                }
            } else {
                // Everything else streams its Boolean cells and is
                // eq-summed — the per-cell map is only ever applied to
                // cube values (§7.2's forbidden-shortcut pin; this is the
                // audited path). **Bit-weighted cells only**: a field
                // cell has no `r''` projection and no twist, and its
                // `pow·g·eq(α, row)` is added in the domain by
                // `verify_row_half` (`docs/zk-lincheck.md` §7.3).
                bit_residual_weight_at(s, i, v, pow, &eq_map, &mut |row, col, wp| {
                    assert!(is_mask || (row < layout.support_rows() && col < layout.wit_cols), "application constraint touches non-witness cell ({row},{col})");
                    w[col] += coeffs[row] * wp;
                });
            }
            // **The mask constraints' field species, in the leaf.** R1′
            // names one field cell, `ζ` (`docs/zk-lincheck.md` §2),
            // whose terminal contribution is `pow·g·eq(α, row)` — the
            // same shape [`add_field_species`] computes for an
            // application cell, and the same value: `coeffs[row]` *is*
            // `Π_l (α_l if bit l of row else 1 + α_l)` over `alpha_lsb`
            // ([`eq_table_bound_order`] builds that table from the challenges in
            // binding order), which is the convention the in-domain
            // species uses. Nothing here is a caller's choice — the
            // coefficient is the constant `1`, the cell is the layout's
            // — so it is computed natively beside R1's pad-cell weights
            // rather than in the verifier's domain, where its `λ^{a}`
            // sat one degree above the recovery chain.
            //
            // **That walk is R2 and R3 as well** — they name
            // their mask-column cells as field cells at coefficient 1 —
            // **and the pad block is a third species**, an orbit cell
            // whose residual weight is `eq(r'', j)` outright
            // (`docs/packing-field.md` §3.1). Both are the layout's, so
            // both stay native here.
            if is_mask {
                s.for_each_field_weight_scaled(i, F128::ONE, &mut |row, col, g| {
                    w[col] += pow * g * coeffs[row];
                });
                s.for_each_orbit_cell(i, &mut |row, col, j| {
                    w[col] += eq[j] * coeffs[row];
                });
            }
        });
        w
    }
}

/// Constraint `i`'s rank-1 term read from `v`, laid out as
/// [`ConstraintSource::values`]: the point `[cols ‖ rows]`, then the slot
/// weights.
fn rank_one_at<V: Ring>(s: &dyn ConstraintSource<V>, i: usize, v: &[F128]) -> Option<mu::RankOne<F128>> {
    let g = s.rank_one(i)?;
    let n_pt = g.n_col_vars + g.n_row_vars;
    Some(mu::RankOne {
        col_point: v[..g.n_col_vars].to_vec(),
        row_point: v[g.n_col_vars..n_pt].to_vec(),
        w_slots: v[n_pt..n_pt + morps_field::PACKING].to_vec(),
        n_rows: g.n_rows,
    })
}

/// [`ConstraintSource::for_each_bit_residual_weight`] with the values read
/// from `v`: the rank-1 tensor expanded over its block, then the bit cells at
/// their coefficients. Bit-only: the field species' `pow·g·eq(α, row)` is
/// added beside it by [`add_field_species`] (`docs/zk-lincheck.md` §7.3).
fn bit_residual_weight_at<V: Ring>(
    s: &dyn ConstraintSource<V>,
    i: usize,
    v: &[F128],
    pow: F128,
    eq_map: &morps_field::F2Map,
    sink: &mut dyn FnMut(usize, usize, F128),
) {
    let slots = |a: F128, w: &[F128]| -> Vec<F128> { w.iter().map(|x| *x * a).collect() };
    if let Some(r1) = rank_one_at(s, i, v) {
        let cols = eq_table(&r1.col_point);
        let mut rows = eq_table(&r1.row_point);
        rows.truncate(r1.n_rows);
        for (x, &ex) in rows.iter().enumerate() {
            for (c, &ec) in cols.iter().enumerate() {
                sink(x, c, residual_weight_fast(eq_map, &slots(ex * ec * pow, &r1.w_slots)));
            }
        }
    }
    s.for_each_bit_cell(i, &mut |row, col, w, k| sink(row, col, residual_weight_fast(eq_map, &slots(pow * k.map_or(F128::ONE, |k| v[k]), w))));
}

/// The application constraints' field species, added to
/// [`TwistWeights::eval`]'s column vector `w` (`docs/zk-lincheck.md` §7.3;
/// the verifier's route is [`mu::mu_at`]'s S2): for every field cell `(y, g)`
/// of constraint `i`,
///
/// ```text
/// w[col(y)] += pow_i · g · eq(α, row(y)),     eq(α, x) = Π_l (1 + α_l + x_l)
/// ```
///
/// `alphas` are the round challenges in binding order (coordinate `l` is
/// `alphas` reversed). `pows` has one power per application constraint;
/// the masks' `ζ` is [`TwistWeights::eval`]'s.
pub(crate) fn add_field_species<V: Arith>(layout: &Layout, sources: &[&dyn ConstraintSource<V>], pows: &[V], alphas: &[V], w: &mut [V]) {
    // `(α_l, 1 + α_l)` per row bit, LSB-first.
    let mut eq_pair: Option<Vec<(V, V)>> = None;
    let mut k = 0usize;
    for src in sources {
        for i in 0..src.len() {
            let pow = &pows[k];
            k += 1;
            // A row cell is a field cell to the dense vector: `pcs.p_hat`
            // is how the verifier contracts it, not a different weight.
            let mut add = |row: usize, col: usize, g: V| {
                // Mask-region isolation (spec §1's rule / D3), the same
                // assert the leaf makes for an application constraint:
                // an application field cell names the caller's grid.
                assert!(row < layout.support_rows() && col < layout.wit_cols, "application constraint touches non-witness cell ({row},{col})");
                let pairs = eq_pair.get_or_insert_with(|| alphas.iter().rev().map(|a| (a.clone(), V::one().add(a))).collect());
                let mut e = pow.mul(&g);
                for (l, (a, na)) in pairs.iter().enumerate() {
                    e = e.mul(if (row >> l) & 1 == 1 { a } else { na });
                }
                w[col] = w[col].add(&e);
            };
            src.for_each_field_cell(i, &mut add);
            src.for_each_row_cell(i, &mut add);
            // A field tensor is its block's cells at their eq weights, to
            // the dense vector.
            src.for_each_field_tensor(i, &mut |row, col, point, g| {
                let n = point.len();
                for c in 0..1usize << n {
                    let e = (0..n).fold(g.clone(), |acc, l| acc.mul(&if (c >> l) & 1 == 1 { point[l].clone() } else { V::one().add(&point[l]) }));
                    add(row, col + c, e);
                }
            });
        }
    }
    debug_assert_eq!(k, pows.len(), "one power per application constraint");
}

/// [`mu::mu_at`] over a whole constraint system at `Native`, assembled as
/// [`super::verify_row_half`] assembles it, the species taking the
/// constraints' own values. `alpha_lsb`, `xi_lsb` LSB-first.
pub(crate) fn mu_native(layout: &Layout, sources: &[&dyn ConstraintSource], lambda: F128, rpp: &[F128], alpha_lsb: &[F128], xi_lsb: &[F128]) -> F128 {
    let eq = eq_table(rpp);
    let n_app = sources.iter().map(|s| s.len()).sum();
    let Batch { app: pows, masks: mask_pows } = batch_coefficients(&lambda, n_app, mask_count(layout));
    let slots: Vec<StatementSlots> = pows.iter().map(|_| StatementSlots { value: 0, rank1: None }).collect();
    // The one constant map, applied **natively**: `Leaf::eval` on the
    // very matrix `verify_row_half` calls through `Source::leaf`, so this
    // reference and the recorded walk cannot disagree about it
    // (`docs/zk-lincheck.md` §7.4).
    let mut map = |m: &LinearMap, x: &[F128]| m.eval(x);
    // The row cells' share, as `verify_row_half` takes it: one
    // `pcs.p_hat` evaluation, the same leaf on the same point.
    let (p_hat, coefs) = p_hat(layout, sources);
    let mut point = batch_point(&lambda, n_app, mask_count(layout));
    point.extend_from_slice(alpha_lsb);
    point.extend_from_slice(xi_lsb);
    point.extend(coefs);
    let rows = morps_core::sym::Formula::eval(&p_hat, &morps_cart::affine::Native, &point)[0];
    rows + mu::mu_at(layout, &mu::Ctx::new(Constants::ring(), &eq, rpp, alpha_lsb, xi_lsb), &mu_species(sources, &slots, &[], &pows), &mask_pows, &mut map)
}

/// The dense terminal weight vector over a whole constraint system
/// ([`TwistWeights::eval`] plus [`add_field_species`]) at the batch's
/// values: the residual table's column sums after the last row fold
/// (`docs/zk-lincheck.md` §7.3).
pub(crate) fn terminal_weight_vector(layout: &Layout, sources: &[&dyn ConstraintSource], lambda: F128, rpp: &[F128], alphas: &[F128]) -> Vec<F128> {
    let mut inp: Vec<F128> = rpp.to_vec();
    inp.extend_from_slice(alphas);
    inp.push(lambda);
    for s in sources {
        for i in 0..s.len() {
            inp.extend(ConstraintSource::<F128>::values(*s, i));
        }
    }
    let n_app = sources.iter().map(|s| s.len()).sum();
    let pows = batch_coefficients(&lambda, n_app, ConstraintSource::<F128>::len(&MaskConstraints { layout })).app;
    let masks = MaskConstraints { layout };
    for i in 0..ConstraintSource::<F128>::len(&masks) {
        inp.extend(ConstraintSource::<F128>::values(&masks, i));
    }
    let mut w = TwistWeights { layout, sources }.eval(&inp);
    add_field_species(layout, sources, &pows, alphas, &mut w);
    w
}
