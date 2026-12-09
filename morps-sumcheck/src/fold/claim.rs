//! Claims: their column weights, the z region's numbering, lifting into a run's dims.

use super::*;
use morps_core::claim::lift_point;

/// A claim's column weight as a vector over the column cube, times `scale`:
/// `eq(cols, c)`, with the block's bits read from the table when there is
/// one. The prover seeds the clear batch's phase-two weight with it; the
/// verifier evaluates the same weight's extension at one point in its
/// closing check.
pub fn col_weight(cl: &MatClaim, nu_c: usize, scale: F128) -> Vec<F128> {
    let own = TermPoint::At(cl.at.cols().to_vec());
    let mut w = term_weight(&own, &cl.weight, nu_c, scale);
    for t in &cl.extra {
        crate::matrix::add_into(&mut w, &term_weight(&t.point, &t.weight, nu_c, scale * t.scale));
    }
    w
}

/// A claim's column weight as eq terms ([`crate::eqmat::EqSum`]), when it
/// is one: every term a tensor ([`ColWeight::Tensor`]), the claim's own at
/// its column point, each extra at its point (the origin's zeros) times its
/// scale. Terms at one point are merged and zero scales dropped, so a
/// claim whose extras restate its own point is one term. `None` when a term
/// carries a block table.
pub(super) fn col_terms(cl: &MatClaim, nu_c: usize) -> Option<crate::eqmat::EqSum> {
    let point = |p: &TermPoint<F128>| match p {
        TermPoint::At(p) => p.clone(),
        TermPoint::Origin => vec![F128::ZERO; nu_c],
    };
    let tensor = |w: &ColWeight<F128>| matches!(w, ColWeight::Tensor);
    if !tensor(&cl.weight) || !cl.extra.iter().all(|t| tensor(&t.weight)) {
        return None;
    }
    let mut out = crate::eqmat::EqSum::new();
    let all = std::iter::once((F128::ONE, cl.at.cols().to_vec())).chain(cl.extra.iter().map(|t| (t.scale, point(&t.point))));
    for (s, p) in all {
        assert_eq!(p.len(), nu_c, "fold: column point of the wrong width");
        match out.terms.iter_mut().find(|t| t.1 == p) {
            Some(t) => t.0 += s,
            None => out.push(s, p),
        }
    }
    out.terms.retain(|t| !t.0.is_zero());
    Some(out)
}

/// One column term's weight over the column cube, times `scale`:
/// `eq(point, c)` with the block's bits read from the table instead.
pub(super) fn term_weight(point: &TermPoint<F128>, weight: &ColWeight<F128>, nu_c: usize, scale: F128) -> Vec<F128> {
    let zeros;
    let point: &[F128] = match point {
        TermPoint::At(p) => p,
        TermPoint::Origin => {
            zeros = vec![F128::ZERO; nu_c];
            &zeros
        }
    };
    assert_eq!(point.len(), nu_c, "fold: column point of the wrong width");
    let (lo, log) = match weight {
        ColWeight::Table(t) => {
            assert!(t.lo_bit + t.log_len <= nu_c, "fold: table block past the column cube");
            (t.lo_bit, t.log_len)
        }
        ColWeight::Tensor => (0, 0),
    };
    // One table, not `2^nu_c` products: `eq` over the coordinates outside
    // the table's block, built once (the scale its seed), then each entry
    // scaled by the block's table value.
    let mut free: Vec<F128> = point[..lo].to_vec();
    free.extend_from_slice(&point[lo + log..]);
    let eqf = morps_field::eq_table_scaled(&free, scale);
    let ColWeight::Table(t) = weight else { return eqf };
    let table = t.dense();
    let low = (1usize << lo) - 1;
    (0..1usize << nu_c)
        .map(|c| {
            let f = (c & low) | ((c >> (lo + log)) << lo);
            eqf[f] * table[(c >> lo) & (table.len() - 1)]
        })
        .collect()
}

/// Lift public claims into a domain as constants. Test-only
/// (`docs/transcript.md` §4.1): a claim lifted from outside is fixed by
/// nothing, so only a test may hand one to a verifier.
#[cfg(any(test, feature = "testing"))]
pub fn public_claims<D: Domain>(claims: &[MatClaim], dom: &D) -> Vec<MatClaim<D::Val>> {
    claims.map(|x| dom.lift(*x))
}

/// The canonical z numbering of committed claims: claim `k` owns `1 + ν_k`
/// consecutive cells, its value first, then its joint point
/// ([`MatPoint::betas`]) coordinate by coordinate, `ν_k` the claim's own
/// `rows + cols` (no padding coordinates). [`z_vector`] lays the honest
/// values out the same way; a layout maps [`morps_core::sym::Slot::Z`] indices to cells
/// through it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZNumbering {
    /// Each claim's `(row vars, col vars)`.
    dims: Vec<(usize, usize)>,
    /// Each claim's first cell, then one past the last claim's.
    starts: Vec<usize>,
}

impl ZNumbering {
    /// Claims at `dims`, in canonical order.
    pub fn new(dims: Vec<(usize, usize)>) -> Self {
        Self::after(0, dims)
    }

    /// Claims at `dims`, numbered from cell `base`: the cells below it are a
    /// level statement's own committed block
    /// (`docs/recursion.md` §3.2), first in the `z` region.
    pub fn after(base: usize, dims: Vec<(usize, usize)>) -> Self {
        let mut starts = Vec::with_capacity(dims.len() + 1);
        starts.push(base);
        for &(r, c) in &dims {
            starts.push(starts[starts.len() - 1] + 1 + r + c);
        }
        Self { dims, starts }
    }

    /// `n_z` claims, every one at `dims`: one fold run's committed claims.
    #[cfg(any(test, feature = "testing"))]
    pub fn uniform(n_z: usize, dims: (usize, usize)) -> Self {
        Self::new(vec![dims; n_z])
    }

    /// Committed claims numbered.
    pub fn len(&self) -> usize {
        self.dims.len()
    }

    /// Whether no claim is numbered.
    pub fn is_empty(&self) -> bool {
        self.dims.is_empty()
    }

    /// Claim `k`'s `(row vars, col vars)`.
    pub fn dims(&self, k: usize) -> (usize, usize) {
        self.dims[k]
    }

    /// Claim `k`'s joint point width, `rows + cols`.
    pub fn width(&self, k: usize) -> usize {
        self.dims[k].0 + self.dims[k].1
    }

    /// Claim `k`'s value cell.
    pub fn value_slot(&self, k: usize) -> u32 {
        self.starts[k] as u32
    }

    /// The cell of coordinate `i` of claim `k`'s joint point (columns
    /// then rows, [`MatPoint::betas`]). Round `i` of a host walking
    /// the whole point has zeroizer coordinate `ν_k − 1 − i`.
    pub fn beta_slot(&self, k: usize, i: usize) -> u32 {
        debug_assert!(i < self.width(k), "fold: coordinate {i} of a {}-coordinate claim", self.width(k));
        (self.starts[k] + 1 + i) as u32
    }

    /// One past the matrix claims' last cell: the cells they use, and
    /// the block below them ([`Self::after`]).
    pub fn cells(&self) -> usize {
        self.starts[self.dims.len()]
    }

    /// The first cell the claims use: the statement block's width.
    pub fn base(&self) -> usize {
        self.starts[0]
    }
}

/// The honest z region of committed claims, in canonical order.
pub fn z_vector(claims: &[MatClaim]) -> Vec<F128> {
    let mut out = Vec::new();
    for cl in claims {
        out.push(cl.value);
        out.extend(cl.at.betas());
    }
    out
}

/// Committed claims as a handle reads them under the commitment's cap
/// ([`Verifier::z_cell`]) on every cell of the canonical numbering
/// (`Node::Z` nodes in a trace, refused by a domain with no commitment). Carries no data: each claim's cubes (`z`)
/// are statement, the values the commitment's.
pub fn committed_claims<D: Domain, T>(v: &mut Verifier<'_, D>, cap: &Fixed<Vec<T>>, z: &ZNumbering) -> Result<Vec<MatClaim<D::Val>>, VerifyError> {
    (0..z.len())
        .map(|k| {
            let betas = (0..z.width(k)).map(|i| v.z_cell(cap, z.beta_slot(k, i))).collect::<Result<_, _>>()?;
            Ok(MatClaim::tensor(MatPoint::from_betas(betas, z.dims(k).1), v.z_cell(cap, z.value_slot(k))?))
        })
        .collect()
}

/// Lift a claim about a smaller matrix into a run's master dims: both
/// points zero-extended (high side), the value unchanged (at a lifted point
/// the lifted MLE equals the native one).
pub fn lift_claim(claim: &MatClaim, dims: (usize, usize)) -> MatClaim {
    MatClaim {
        at: claim.at.lifted(dims),
        value: claim.value,
        // The lift adds *high* bits; a block sits at low bits and stays put.
        weight: claim.weight.clone(),
        extra: claim
            .extra
            .iter()
            .map(|t| ColTerm {
                scale: t.scale,
                // The lift adds high coordinates, all zero: the origin
                // stays the origin, and an explicit point grows.
                point: match &t.point {
                    TermPoint::At(p) => TermPoint::At(lift_point(p, dims.1)),
                    TermPoint::Origin => TermPoint::Origin,
                },
                weight: t.weight.clone(),
            })
            .collect(),
    }
}
