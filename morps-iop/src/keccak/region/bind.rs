//! Claims off the wire: the obligation every protocol in this tree puts on
//! its caller (a claim's value arrives bound, chained or fresh), the phase
//! that discharges it and the cursor its wire is replayed through
//! (docs/selector-level.md §3).
//!
//! Entry points: [`bind_values`] sends fresh values as a phase of
//! [`ClaimedSum`] messages in batching order, and [`read_values`] reads
//! them; `bind_set` and `read_set` (test-only) do the same for a
//! `ClaimSet`, `read_set` lifting the points from the caller's public copy.
//! [`super::split`]'s `σ_Y` is chained and nobody binds it.

use morps_core::F128;
use morps_core::VerifyError;
use morps_core::channel::{ClaimedSum, Count, Prover, Shape, Sink, Verifier};
use morps_core::sym::{Domain, Sinks, Source as _};

#[cfg(any(test, feature = "testing"))]
use super::tables::ClaimSet;

// -------------------------------------------------------- the phase

/// The caller's obligation as a protocol: one [`ClaimedSum`] per value,
/// in batching order, and nothing else.
pub const BOUND: Shape = Shape::new(&[(ClaimedSum::KIND, Count::Var)]);

/// The prover's side of the obligation: publish `values` as one phase of
/// [`ClaimedSum`] messages, before the protocol that batches them squeezes
/// its first challenge.
pub fn bind_values<S: Sinks>(ch: &mut Prover<S>, values: &[F128]) {
    ch.run_phase(BOUND, values.len(), |k| {
        for &v in values {
            k.message(ClaimedSum::new([v]));
        }
    });
}

/// The verifier's side: read `n` values off the handle's stream at the
/// same transcript position, in the handle's domain.
///
/// # Errors
///
/// If the stream does not hold `n` values there.
pub fn read_values<D: Domain>(v: &mut Verifier<D>, n: usize) -> Result<Vec<D::Val>, VerifyError> {
    v.run_phase(BOUND, n, |src| (0..n).map(|_| Ok(src.scalar::<ClaimedSum>()?)).collect())
}

/// [`bind_values`] over a [`ClaimSet`]'s values, in the set's order (the
/// order [`super::select`] batches them in).
#[cfg(any(test, feature = "testing"))]
pub fn bind_set<S: Sinks>(ch: &mut Prover<S>, set: &ClaimSet) {
    let values: Vec<F128> = set.claims.iter().map(|c| c.value).collect();
    bind_values(ch, &values)
}

/// The set a verifier batches: the caller's public regions and points
/// lifted into the domain, carrying the values [`read_values`] read.
/// Entries of `values` past `set.claims` are the caller's. Test-only
/// (`docs/transcript.md` §4.1): the points are lifted from outside,
/// fixed by nothing.
///
/// # Panics
///
/// If `values` is shorter than the set's claims.
#[cfg(any(test, feature = "testing"))]
pub fn read_set<D: Domain>(v: &Verifier<D>, set: &ClaimSet, values: &[D::Val]) -> ClaimSet<D::Val> {
    use morps_field::ZipEq;
    assert!(values.len() >= set.claims.len(), "read_set: {} values for {} claims", values.len(), set.claims.len());
    ClaimSet {
        side: set.side,
        claims: set
            .claims
            .iter()
            .zip_eq(&values[..set.claims.len()])
            .map(|(c, value)| super::tables::RegionClaim { region: c.region, point: c.point.iter().map(|&x| v.lift(x)).collect(), value: value.clone() })
            .collect(),
    }
}
