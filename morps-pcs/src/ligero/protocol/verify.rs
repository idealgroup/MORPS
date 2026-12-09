//! The verifier's two halves: `verify_row_half`, `verify_query_half`.

use super::beep::RoundSamples;
use super::*;
use morps_core::cs::{Sample, SampleAnswers};
use morps_core::sym::{Formula, Leaf, one_output};
use morps_field::ZipEq;

// ------------------------------------------------------ the two halves

/// The application constraints as `μ̃(ξ)`'s species
/// (`docs/zk-lincheck.md` §7.3), one [`mu::Species`] per constraint in λ
/// order. A rank-1 tensor (S1), bit-weighted cells (S3) and field cells (S2)
/// are summands of one residual weight, so they add. A rank-1 term's point
/// and weights are statement data, taken from `read` ([`Stated::of`]) when
/// its slot names them and from the constraint's values otherwise.
pub(super) fn mu_species<V: Arith>(sources: &[&dyn ConstraintSource<V>], slots: &[StatementSlots], read: &[V], pows: &[V]) -> Vec<mu::Species<V>> {
    let mut out = Vec::with_capacity(pows.len());
    let mut k = 0usize;
    for s in sources {
        for i in 0..s.len() {
            let slot = &slots[k];
            let pow = pows[k].clone();
            k += 1;
            // The constraint's values in the value ring: the rank-1
            // term's from `read` when it stated them, then
            // one coefficient per cell from the constraint itself.
            let vals: Vec<V> = match &slot.rank1 {
                Some(r) => {
                    let mut v: Vec<V> = read[r.clone()].to_vec();
                    v.extend(s.values(i).into_iter().skip(r.len()));
                    v
                }
                None => s.values(i),
            };
            let rank1 = s.rank_one(i).map(|g| {
                // The column factor is the claim's tensor over the box's
                // whole row, so the block must be the whole of that cube.
                assert_eq!(g.n_cols, 1usize << g.n_col_vars, "rank-1 column point inconsistent with the committed width");
                let n_pt = g.n_row_vars + g.n_col_vars;
                // The claim's point is `[cols ‖ rows]`, LSB-first.
                mu::RankOne {
                    col_point: vals[..g.n_col_vars].to_vec(),
                    row_point: vals[g.n_col_vars..n_pt].to_vec(),
                    w_slots: vals[n_pt..n_pt + morps_field::PACKING].to_vec(),
                    n_rows: g.n_rows,
                }
            });
            let mut bits = Vec::new();
            s.for_each_bit_cell(i, &mut |row, col, w, idx| {
                // `κ_i[w]` of the cell's fixed vector: constants of the
                // shape, the coefficient riding separately into `L`.
                bits.push(mu::BitCell { row, col, kappa: twist::kappa_of(w).into_boxed_slice(), coeff: idx.map(|j| vals[j].clone()) });
            });
            let mut fields = Vec::new();
            s.for_each_field_cell(i, &mut |row, col, g| fields.push(mu::FieldCell { row, col, g }));
            let mut tensors = Vec::new();
            s.for_each_field_tensor(i, &mut |row, col, point, g| tensors.push(mu::TensorCells { row, col, point: point.to_vec(), g }));
            out.push(mu::Species { pow, rank1, bits, fields, tensors });
        }
    }
    debug_assert_eq!(k, pows.len(), "one power per application constraint");
    out
}

/// What the row half hands the query half, each in the verifier's domain:
/// the row challenges `α` in binding order, the row rounds' nonces and the
/// challenges carrying their grind bits, and `ū` as its `UBar` reads
/// returned it (`docs/proof-format.md` §5.2).
#[derive(Clone, Debug)]
pub struct RowHalf<V> {
    /// The first `ν` round challenges, round 1 first.
    pub alphas: Vec<V>,
    /// Each row round's nonce as the stream carried it; empty when the fold
    /// does not grind. The query half checks that each is a widened `u64`.
    pub fold_nonces: Vec<V>,
    /// The challenge after each `α_i`, whose lane 1 carries round `i`'s
    /// grind bits (`docs/pcs-interface.md` §9); empty when the fold does not
    /// grind. The query half checks them (`verify_query_half`).
    pub fold_grinds: Vec<V>,
    /// `ū`, the layout's `K` elements, as the stream carried them.
    pub u_bar: Vec<V>,
}

/// The row half of the opening's verifier: the λ batch, the ring switch and
/// `V_bits`, the `r''` projection, the `ν` row rounds with the samples after
/// each (`docs/beep-opening.md` §3.2; round 1's the commitment's `sample`),
/// `ū`, the `ν_c` column rounds and the terminal `(μ̃(ξ) + B̃(ξ))·ũ(ξ)`, on
/// the caller's handle in any [`Domain`]; the
/// mirror of [`prove_committed`] up to the nonce. Non-`Arith` steps are the
/// leaves `pcs.orbit_check`, `core.eq_table` at `r''` and `pcs.row_mle`.
///
/// `Padded` must not be used: the opening's messages carry no pads, so a
/// padded run would claim pad slots the prover never committed, and
/// `pcs.orbit_check` refuses non-public inputs.
///
/// Every value the opening proves is fixed by type: the claimed values and
/// rank-1 shapes come from the constraints ([`ConstraintSource::value`]) in
/// the handle's domain, which the caller's transcript derived and bound
/// before `λ` ([`crate::zk::Pcs::verify`]).
/// [`verify_query_half`] must follow on the same handle. The terminal
/// refuses at "the opening's row half".
pub fn verify_row_half<D: Domain>(
    layout: &Layout,
    sample: &Sample<D::Val>,
    sources: &[&dyn ConstraintSource<D::Val>],
    fold_grind: u32,
    v: &mut Verifier<D>,
) -> Result<RowHalf<D::Val>, VerifyError> {
    layout.validate();
    let nu = layout.nu();
    let nu_c = layout.nu_cols();
    let msg_len = layout.msg_len();

    let stated = Stated::of(sources);
    let (read, slots) = (&stated.elems, &stated.slots);
    let (p_hat, coefs) = p_hat(layout, sources);
    let lambda = v.challenge();
    // The shape's constants (`κ`, `θ`, a fixed rank-1 geometry) in the domain.
    let k = v.constants();
    // The batch's coefficients, from the one place that rule lives
    // ([`batch_coefficients`]): an eq tensor over λ's conjugates for the
    // application constraints and R2, R3, and R1′ at **1** — exactly as
    // [`for_each_constraint`] walks them, and no mask coefficient at all
    // when the layout's mask region is empty. The mask constraints are
    // zero-valued, so they multiply no value; what wants them is
    // `μ̃(ξ)`'s S4–S6 (`docs/zk-lincheck.md` §7.3).
    let n_masks = mask_count(layout);
    let Batch { app: pows, masks: mask_pows } = batch_coefficients(&lambda, slots.len(), n_masks);
    // `v = Σ_i w_i c_i` in the domain, over the claimed values as the
    // constraints hold them ([`Stated`]). The coefficients are kept, not
    // just consumed: the field species at the terminal below needs
    // constraint `i`'s as a domain value, and it must be the *same* one
    // the value used.
    let mut value = D::Val::zero();
    for (sl, pow) in slots.iter().zip_eq(&pows) {
        value = value.add(&pow.mul(&read[sl.value]));
    }

    // Head: `t` and u-sum #1, then r''.
    let (orbit, v_field, eq, rpp) = v.run_phase(OPENING_SWITCH, 0, |src| {
        let mut orbit: Vec<D::Val> = Vec::with_capacity(morps_field::PACKING - 1);
        let head = src.clear_message::<SHatHead>()?;
        orbit.extend_from_slice(&head[..SHatHead::ARITY]);
        for _ in 0..crate::msg::shat_msgs(morps_field::PACKING) {
            let m = src.clear_message::<SHat>()?;
            orbit.extend_from_slice(&m[..SHat::ARITY]);
        }
        // u-sum #1: the fixed derivation `Σ_{i≥1} t_i^{2^{-i}}`, as one
        // F₂-linear leaf rather than 127 squaring chains (OQ 4). It is a
        // **derivation, not a check** (`docs/zk-lincheck.md` §3.2): a
        // field cell's weight is not in `t` while its value is in `v`, so
        // `V_field := v + Σ_{i≥1} t_i^{2^{-i}}` (characteristic 2) is the
        // batch's field part plus `t*_0` — the quantity the residual claim
        // below is raised by.
        let checked = src.formula(&OrbitCheck, &orbit)?;
        let v_field = checked[0].add(&value);

        let rpp = src.challenges(morps_field::LOG_PACKING);
        // u-sum #2's eq table is `core.eq_table`, and the projection
        // `s₀ = Σ_{i≥1} eq(r'',i)·t_i` stays in the domain: it is
        // F_{2^128}-bilinear, which is exactly what `Arith` is for. The
        // table's entry 0 is read only at `μ̃(ξ)`.
        let eq = src.formula(&EqTable, &rpp)?;
        Ok((orbit, v_field, eq, rpp))
    })?;
    let mut s0 = D::Val::zero();
    for (e, t) in eq[1..].iter().zip_eq(&orbit) {
        s0 = s0.add(&e.mul(t));
    }
    // The residual claim is `s₀ + V_field`: `W′(y)` gains `G(y)`, the
    // batched field weights, and `Σ_y f(y)·G(y)` is `V_field`.
    //
    // **The row rounds, each ground** (`docs/pcs-interface.md` §9): one
    // phase a round — its pair (c₂ on the wire, c₁ chained,
    // `morps_core::round::sum_round`), its nonce when the fold grinds,
    // then `α_i` and the challenge whose lane 1 carries the grind bits.
    // Both checks — the grind's bits, and the nonce being a widened `u64`
    // (`docs/proof-format.md` §3.3) — are the query half's, beside the
    // query nonce's: a level's tape records this half, and its walk decides
    // nothing on the values it reads.
    //
    // **The samples** (`docs/beep-opening.md` §3.1, §3.2): after round `j`'s
    // `α_j`, round `j + 1`'s points and answers, then `γ_j`, which adds
    // round `j`'s claims to the running one; `γ_ν` follows `ū`.
    let ground = fold_grind > 0;
    let mut claim = s0.add(&v_field);
    let (mut alphas, mut fold_nonces, mut fold_grinds) = (Vec::with_capacity(nu), Vec::new(), Vec::new());
    let mut current = RoundSamples::read(sample)?;
    let (mut points, mut gammas) = (Vec::with_capacity(nu), Vec::with_capacity(nu));
    for j in 0..nu {
        claim = v.run_phase(ROW_ROUND, ground as usize, |src| {
            let pair = src.clear_message::<RoundPair>()?;
            if ground {
                fold_nonces.push(src.clear_message::<FoldNonce>()?[0].clone());
            }
            let a = src.challenge();
            if ground {
                fold_grinds.push(src.challenge());
            }
            let next = morps_core::round::sum_round(&claim, &pair[..RoundPair::ARITY], &a).1;
            alphas.push(a);
            Ok(next)
        })?;
        if j + 1 < nu {
            let (next, gamma) = v.run_phase(morps_core::cs::SAMPLE, 1, |src| {
                let z = [src.challenge(), src.challenge()];
                let m = src.clear_message::<SampleAnswers>()?;
                Ok((RoundSamples::of(z, &m[..SampleAnswers::ARITY]), [src.challenge(), src.challenge()]))
            })?;
            claim = claim.add(&current.claim(&alphas[j], &gamma));
            points.push(std::mem::replace(&mut current, next).z);
            gammas.push(gamma);
        }
    }
    // `eq_r` leaves the head with the rest: `μ̃(ξ)` batches its species
    // by these very 128 values — `e_i = eq(r'',i)·L^{2^i}` — so the
    // terminal reads the `core.eq_table` call the projection already
    // made rather than making a second one. `r''` itself comes with it,
    // for the pad species' closed form (`docs/packing-field.md` §3.1).
    let eq_r = eq;

    // The row `ū`, absorbed before the column rounds so that they are a
    // sumcheck on sent data (`docs/pcs-interface.md` §9). It is read
    // nowhere else in the domain: the terminal takes `ũ(ξ)` from
    // `pcs.row_mle`, whose context is this same row, and the query half
    // encodes it. Its reads are clear, so every domain's value is the
    // element the stream carried.
    const ROW_HALF: &str = "the opening's row half";
    let (u_bar, row, gamma) = v
        .run_phase(OPENING_ROW, ubar_msgs(msg_len), |src| {
            let mut u_bar = Vec::with_capacity(msg_len);
            for _ in 0..ubar_msgs(msg_len) {
                u_bar.extend_from_slice(&src.clear_message::<UBar>()?[..UBar::ARITY]);
            }
            let row = u_bar.iter().map(|x| x.public().ok_or("ū: a clear read with no value")).collect::<Result<Vec<F128>, _>>()?;
            Ok((u_bar, row, [src.challenge(), src.challenge()]))
        })
        .map_err(morps_core::error::at(ROW_HALF))?;
    // The last round's batch, from `ū`'s digest (§3.2 row 7).
    claim = claim.add(&current.claim(&alphas[nu - 1], &gamma));
    points.push(current.z);
    gammas.push(gamma);

    // The **column rounds** (`docs/zk-lincheck.md` §3.3): the same
    // claim carried on over the column variables of
    // `Σ_j μ(j)·u(j)`, with `μ(j) = W̃′_j(α)` and `u(j) = ū_{phys(j)}`
    // both multilinear once zero-extended to `2^{ν_c}`. Same kind, same
    // recovery, no grind; the terminal after them is a single product.
    let terminal = v.run_phase(COLUMN_ROUNDS, nu_c, |src| {
        let (xis, claim) = src.clear_sum_rounds::<RoundPair>("pcs opening columns", nu_c, claim)?;
        let xis = xis.as_bound();

        // Terminal check: `μ̃(ξ)·ũ(ξ) = g_{ν_c}(ξ_last)`, the column
        // sumcheck's ending (`docs/zk-lincheck.md` §3.3). The
        // column rounds bind the top column bit first, as the row rounds
        // bind the top row bit, so the point ξ is the challenges
        // reversed — the `alpha_lsb` convention on the other axis.
        //
        // **`ũ(ξ)` is a leaf**, `pcs.row_mle`: the multilinear extension
        // of the row at ξ. A native verifier answers it from `ū`. A
        // recursive verifier never evaluates it: the call is a claim on
        // the child's row, which the parent discharges in the SC
        // consumer's short sumcheck (`docs/recursion.md` §3.5).
        let xi_lsb: Vec<D::Val> = xis.iter().rev().cloned().collect();
        let row_leaf = row_mle(layout, &row);
        let u_at_xi = one_output(src.leaf(&row_leaf, &xi_lsb)?, row_leaf.id())?;
        let alpha_lsb: Vec<D::Val> = alphas.iter().rev().cloned().collect();
        // `μ̃(ξ)` is **arithmetic**, for every layout: [`mu::mu_at`]
        // writes every species of the residual weight — the rank-1
        // tensor through the twist identity, the field cells, the
        // bit-weighted cells, and the three mask constraints — as a
        // closed form in the verifier's own domain.
        //
        // The rank-1 species' `κ_i[w]` goes through `core.linear_map` on
        // `pcs.untwisted_duals` — one call per rank-1 claim
        // (`docs/zk-lincheck.md` §7.4). The oracle is
        // `Source::leaf`, so the call lands in the census in the order
        // the species are walked; a refusal is carried out of the
        // closure rather than unwrapped, since `μ̃(ξ)` has no error
        // channel of its own.
        let species = mu_species(sources, slots, read, &pows);
        // **`P̂`'s rows, one leaf output** (`pcs.p_hat`,
        // `docs/recursion.md` §2.5): the batch's row cells
        // are not a species here. Their whole contraction at
        // `(y, α, ξ)` is one call, whose point is the batch's own
        // conjugates and the two round points; a batch with no row cell
        // makes no call.
        let p_hat = if coefs.is_empty() {
            D::Val::zero()
        } else {
            let mut point = batch_point(&lambda, slots.len(), n_masks);
            point.extend(alpha_lsb.iter().cloned());
            point.extend(xi_lsb.iter().cloned());
            point.extend(coefs);
            one_output(src.formula(&p_hat, &point)?, p_hat.name())?
        };
        let mut map_err: Option<morps_core::VerifyError> = None;
        let mu = {
            let mut map = |m: &LinearMap, x: &[D::Val]| -> Vec<D::Val> {
                match src.leaf(m, x) {
                    Ok(y) => y,
                    Err(e) => {
                        map_err.get_or_insert(e);
                        vec![D::Val::zero(); m.n_out()]
                    }
                }
            };
            mu::mu_at(layout, &mu::Ctx::new(k, &eq_r, &rpp, &alpha_lsb, &xi_lsb), &species, &mask_pows, &mut map)
        };
        if let Some(e) = map_err {
            return Err(e);
        }
        // `B̃(ξ)`, the samples' column weights (§3.1): closed form.
        let b = super::b_tilde(&points, &gammas, &alphas, &xi_lsb);
        src.emit(mu.add(&p_hat).add(&b).mul(&u_at_xi).add(&claim));
        Ok(())
    });
    terminal.map_err(morps_core::error::at(ROW_HALF))?;
    Ok(RowHalf { alphas, fold_nonces, fold_grinds, u_bar })
}

/// **The query half of the opening's verifier**, continuing where
/// [`verify_row_half`] left the handle, written once over [`Domain`]: the
/// nonce, the stream's last read (`docs/proof-format.md` §3.3, §5.1), then
/// `n_queries` squeezes, then one query set over the commitment
/// ([`Verifier::query_set`], `docs/query-sets.md` §4): its cap `cap`, the
/// commitment's reads (`n_queries` fixes its depth, [`Layout::cap_depth`],
/// so a colliding squeeze cannot move the tree's shape), its fold at `α`
/// and its target `Enc(ū)`, its grinds `grind`'s; the stream must then be
/// exhausted ([`Verifier::finish`]). It refuses under the set's labels
/// (`morps_core::query::check`).
pub fn verify_query_half<D: Domain>(
    layout: &Layout,
    code: &morps_core::code::OpeningCode,
    cap: &[D::Val],
    n_queries: usize,
    grind: Grind,
    rows: &RowHalf<D::Val>,
    v: &mut Verifier<D>,
) -> Result<(), VerifyError> {
    // `n_queries ≤ q` is the mask region's budget — `q` uniform
    // symbols per row are what let that many columns be opened without
    // leaking — so with no region there is no ceiling to check.
    if (layout.masks() && n_queries + layout.sample_values() > layout.q)
        || n_queries == 0
        || grind.query > 64
        || grind.fold > 64
        || rows.alphas.len() != layout.nu()
        || rows.fold_grinds.len() != if grind.fold > 0 { layout.nu() } else { 0 }
        || rows.fold_nonces.len() != rows.fold_grinds.len()
        || rows.u_bar.len() != layout.msg_len()
        || cap.len() != 2 * layout.cap_len(n_queries)
    {
        return Err("shape".into());
    }
    let (Ok(log_domain), Ok(n_rows), Ok(query), Ok(fold)) =
        (layout.log_domain.try_into(), layout.n_rows.try_into(), grind.query.try_into(), grind.fold.try_into())
    else {
        return Err("shape".into());
    };
    let (nonce, queries) = v.run_phase(OPENING_QUERY, 0, |src| {
        let nonce = src.clear_message::<PowNonce>()?[0].clone();
        Ok((nonce, src.challenges(n_queries)))
    })?;
    v.query_set(morps_core::query::Opening {
        root: cap.to_vec(),
        queries,
        log_domain,
        grind: query,
        rows: n_rows,
        salted: layout.salt_bytes > 0,
        point: rows.alphas.iter().rev().cloned().collect(),
        fold_grind: fold,
        nonce,
        fold_nonces: rows.fold_nonces.clone(),
        fold_grinds: rows.fold_grinds.clone(),
        code,
        message: rows.u_bar.clone(),
    })?;
    v.finish()
}
