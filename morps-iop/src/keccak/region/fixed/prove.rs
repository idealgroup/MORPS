use morps_core::F128;
use morps_core::VerifyError;
use morps_core::channel::{Prover, Verifier};
use morps_core::sym::{Arith, Domain, Leaf, Sinks, one_output};
use morps_field::{ZipEq, eq_table};

use crate::keccak::live::Live;
use crate::keccak::region::layout::HashLayout;
use crate::keccak::region::select::{Carried, InstanceFactor, WeightTerm};
use crate::keccak::region::{Accessor, bits_mle_in};
use morps_core::bits::CellSet;

use super::framing::Kind;
use super::leaf::fixed_leaves;
use super::spec::{FixedClaimSpec, specs, try_specs};
use super::vectors::{FixedVector, VectorRows, n_vectors};

/// How many coordinates the claims' one point `ρ` has, each squeezed
/// (`docs/hash-function.md` §5.1): as many as the widest claim has. Every
/// claim's point is a prefix ([`FixedClaimSpec::rho_low`],
/// [`FixedClaimSpec::rho_high`]); the claims of one kind share `ρ_low`.
pub(super) fn span(specs: &[FixedClaimSpec]) -> usize {
    specs.iter().map(|s| s.cut_lg() + s.high.local_bits()).max().unwrap_or(0)
}

/// The claims, in [`specs`]' order, at the prefixes of `rho` ([`span`]):
/// `C̃(ρ_low) · mass_B(ρ_high)`, `C̃(ρ_low)` read from `leaves` where deferred and evaluated here (memoized within a kind)
/// where not — or, for a per-block claim, the leaf itself — each one
/// child's, times the children's scales `live` over the box's child axis
/// ([`FixedClaimSpec::scaled`]).
pub(super) fn carried_claims<R: Arith>(specs: &[FixedClaimSpec], rho: &[R], leaves: &[R], live: &Live<R>) -> Result<Vec<Carried<R>>, String> {
    let mut out = Vec::with_capacity(specs.len());
    let mut seen: Vec<(Kind, &morps_core::bits::Bits, R)> = Vec::new();
    for s in specs {
        let (rho_low, rho_high) = (s.rho_low(rho), s.rho_high(rho).to_vec());
        let leaf = |k: usize| -> Result<R, String> { leaves.get(k).cloned().ok_or_else(|| format!("{}: no leaf for vector {k}", s.name())) };
        let value = match s.vector {
            // Per block: the leaf is the contraction itself, and nothing
            // is multiplied here.
            Some(k) if s.kind.per_block() => s.scaled(&leaf(k)?, &rho_high, live),
            // Deferred: the leaf's output, evaluated by nobody here.
            // Its claim leaves with the accumulator.
            Some(k) => s.scaled(&leaf(k)?.mul(&s.mass(&rho_high)), &rho_high, live),
            // An all-zero constant is the zero claim: no extension, no
            // mass, no multiplication. That is CH-3's capacity check.
            None if s.popcount() == 0 => R::zero(),
            None => {
                let c = match seen.iter().find(|(k, b, _)| *k == s.kind && *b == &s.constant) {
                    Some((_, _, v)) => v.clone(),
                    None => {
                        let v = bits_mle_in(&s.constant, rho_low);
                        seen.push((s.kind, &s.constant, v.clone()));
                        v
                    }
                };
                s.scaled(&c.mul(&s.mass(&rho_high)), &rho_high, live)
            }
        };
        out.push(Carried {
            // A fixed-bytes claim pins cells of the relation, on
            // `Preimages`, and rides that side's selector — but for the
            // grind, whose bits are an output and ride `Hashes`'.
            side: s.kind.side(),
            factor: InstanceFactor::Accessor { high: s.high.clone(), rho: rho_high },
            terms: vec![WeightTerm { scale: R::one(), lows: s.pieces.clone(), rho_low: rho_low.to_vec() }],
            value,
        });
    }
    Ok(out)
}

/// The prover's fixed-bytes claims: squeeze the point (`span`), take each deferred vector's leaf from `file`, and
/// compute the values in [`specs`]' order, ready for
/// [`super::select::prove_select`](crate::keccak::region::select::prove_select)'s `carried` list (`Preimages`; the
/// grind's on `Hashes`). Call it before `prove_select`.
///
/// `file` is the prover's copy of the deferred constants (honestly
/// [`vectors`](super::vectors::vectors)`(layout)`). The leaves are neither sent nor absorbed; the
/// verifier takes its own ([`run_fixed`]).
///
/// # Panics
///
/// If the layout is not an opening's ([`try_specs`]), or `file` does
/// not have one entry per deferred vector.
#[must_use = "the carried claims: a later run must batch them"]
pub fn prove_fixed<S: Sinks>(ch: &mut Prover<S>, layout: &HashLayout, file: &[FixedVector], live: &Live<F128>) -> Vec<Carried> {
    let specs = specs(layout);
    let n = n_vectors(&specs);
    assert_eq!(file.len(), n, "prove_fixed: a file of {} for {n} deferred vectors", file.len());
    let rho = ch.challenges(span(&specs));
    let fl = fixed_leaves(&specs, file).unwrap_or_else(|e| panic!("prove_fixed: {e}"));
    let leaves: Vec<F128> = fl.iter().map(|(leaf, s)| leaf.eval(&s.leaf_point(&rho))[0]).collect();
    carried_claims(&specs, &rho, &leaves, live).unwrap_or_else(|e| panic!("prove_fixed: {e}"))
}

/// The verifier's side of [`prove_fixed`], in the handle's domain: the
/// same point, prefixes and order, each deferred constant a leaf output
/// ([`FixedLeaf`](super::FixedLeaf)) over `file` (the verifier's [`vectors`](super::vectors::vectors)`(layout)`),
/// used as the claim's constant factor, or as its value for a per-block
/// claim.
pub fn run_fixed<D: Domain>(v: &mut Verifier<D>, layout: &HashLayout, file: &[FixedVector], live: &Live<D::Val>) -> Result<Vec<Carried<D::Val>>, VerifyError> {
    let specs = try_specs(layout).map_err(|e| format!("fixed: {e}"))?;
    let n = n_vectors(&specs);
    if file.len() != n {
        return Err(format!("fixed: a file of {} for {n} deferred vectors", file.len()).into());
    }
    let rho = v.challenges(span(&specs));
    let fl = fixed_leaves(&specs, file).map_err(|e| format!("fixed: {e}"))?;
    // The tensor vectors' leaves take `ρ_low` alone; the per-block ones'
    // take the `ρ_high` of the claim their box is too.
    let mut leaves: Vec<D::Val> = Vec::with_capacity(n);
    for (leaf, s) in &fl {
        leaves.push(one_output(v.leaf(leaf, &s.leaf_point(&rho))?, leaf.id())?);
    }
    Ok(carried_claims(&specs, &rho, &leaves, live).map_err(|e| format!("fixed: {e}"))?)
}

/// The decider's check, played at `F128`: every carried claim that names a
/// deferred vector, in [`specs`]' order, has the value of the shape's own
/// vector contracted against the claim's weight (box at `ρ_high`, cut map
/// at `ρ_low`). For a tensor vector the carried value is the leaf (one
/// instance) times the box's mass, so this also checks the vector's rows
/// over the whole box are that instance's. The contraction reads the box,
/// not `X`'s whole index. Not on the proof's path.
///
/// # Errors
///
/// If `carried` is not one claim per spec, or a claim naming a vector does
/// not hold of it, naming the vector.
#[cfg(any(test, feature = "testing"))]
pub fn check_contractions(layout: &HashLayout, carried: &[Carried]) -> Result<(), String> {
    use super::vectors::vectors;
    use crate::keccak::layout::STATE_VARS;
    let all = specs(layout);
    let file = vectors(layout);
    if carried.len() != all.len() {
        return Err(format!("{} claims for {} specs", carried.len(), all.len()));
    }
    for (s, c) in all.iter().zip_eq(carried) {
        let Some(k) = s.vector else { continue };
        let v = file.get(k).ok_or_else(|| format!("{}: vector {k} of a file of {}", s.name(), file.len()))?;
        let InstanceFactor::Accessor { high, rho } = &c.factor else {
            return Err(format!("{}: a fixed claim carries a box, not a shift", s.name()));
        };
        let rho_low = &c.terms.first().ok_or_else(|| format!("{}: a claim with no cut", s.name()))?.rho_low;
        if high.bits + STATE_VARS != v.lg || rho.len() != high.local_bits() || rho_low.len() != s.cut_lg() {
            return Err(format!("{}: a weight that is not over the vector's index", v.name));
        }
        if contract(v, &[(high.clone(), rho.clone())], &s.pieces, rho_low) != c.value {
            return Err(format!("{}: the claimed value is not the vector's at the point", v.name));
        }
    }
    Ok(())
}

/// A vector's column contracted against a claim's weight: `Σ_b Σ_p` over
/// the boxes' instance rows and the pieces' cells of
/// `eq(ρ_high, local) · eq(ρ_low, local) · column[cell + 4096·instance]`.
///
/// The column's rows come from [`FixedVector::rows`], each distinct one
/// once: the instances' `eq(ρ_high, ·)` mass is summed per row, and each
/// row's pieces contraction is taken once and multiplied by its mass. A
/// written-out column is read row by row ([`contract_by_row`]).
pub(super) fn contract(v: &FixedVector, rows: &[(Accessor, Vec<F128>)], pieces: &[Accessor], rho_low: &[F128]) -> F128 {
    let Some(table) = v.rows() else {
        return contract_by_row(v, rows, pieces, rho_low);
    };
    let mut mass = vec![F128::ZERO; table.distinct.len()];
    for (high, rho) in rows {
        let eq_high = eq_table(rho);
        for (h_local, h_flat) in high.cells() {
            match table.of.get(h_flat) {
                Some(&id) if id != VectorRows::ZERO => mass[id as usize] += eq_high[h_local],
                _ => {}
            }
        }
    }
    let eq_low = eq_table(rho_low);
    table.distinct.iter().zip_eq(&mass).filter(|(_, m)| **m != F128::ZERO).fold(F128::ZERO, |out, (row, m)| out + *m * pieces_inner(row, pieces, &eq_low))
}

/// [`contract`] one instance row at a time, each read by
/// [`FixedVector::block_at`]: the oracle, and the path for a written-out
/// (perhaps edited) column.
pub(super) fn contract_by_row(v: &FixedVector, rows: &[(Accessor, Vec<F128>)], pieces: &[Accessor], rho_low: &[F128]) -> F128 {
    let eq_low = eq_table(rho_low);
    let mut out = F128::ZERO;
    for (high, rho) in rows {
        let eq_high = eq_table(rho);
        for (h_local, h_flat) in high.cells() {
            out += eq_high[h_local] * pieces_inner(&v.block_at(h_flat), pieces, &eq_low);
        }
    }
    out
}

/// One instance row against the pieces: `Σ_p Σ_cell eq(ρ_low, local)` over
/// the pieces' cells the row sets.
fn pieces_inner(row: &CellSet, pieces: &[Accessor], eq_low: &[F128]) -> F128 {
    let mut inner = F128::ZERO;
    for p in pieces {
        for (l_local, cell) in p.cells() {
            if row.get(cell) {
                inner += eq_low[l_local];
            }
        }
    }
    inner
}
