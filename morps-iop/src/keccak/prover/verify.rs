//! One layer reduction, written once against an abstract value domain.
//!
//! [`layer_relation`] replays the transcript, advances the claim through
//! every round, and states the layer's terminal identity by
//! [`Source::emit`]. At `Native` an emitted relation is a check discharged
//! on the spot; at `Trace` it is a check of the recorded tape.
//!
//! The output layer's weight is a selector's terms, read by one call; every
//! other layer's is deferred to the chain's accumulation. No verifier
//! builds or folds a 4,096-cell `P` (the tables live on the prover's side,
//! [`crate::keccak::weight`]).

use morps_core::F128;
use morps_core::VerifyError;
use morps_core::channel::Verifier;
use morps_core::sym::{Arith, Domain, Source};

use crate::keccak::layout::{StateFold, chi_point};
use crate::keccak::msg::{DenseTail, EqTail, Slices};
use crate::keccak::region::select::Landed;

/// The claim a layer run leaves for the layer below, in the domain's
/// value type: the outgoing point and the value claimed there.
#[derive(Debug, PartialEq, Eq)]
#[must_use = "the claim a layer leaves: the layer below must reduce it"]
pub struct VerifiedLayer<V = F128> {
    /// `nu + 12` coordinates LSB-first in index layout
    /// ([`crate::keccak::layout::point`]), in the domain's value type.
    pub out_point: Vec<V>,
    /// The outgoing claim value: the five slices' MLE at the `x` point.
    pub out_claim: V,
}

morps_core::map_val!(VerifiedLayer { vec out_point, val out_claim });

/// What a **deferred** layer run leaves ([`run_deferred_layer`]): the
/// claim for the layer below, and the layer's own claim about `m`, which
/// it did not check. The χ prover returns it too, at `F128`.
#[derive(Debug, PartialEq, Eq)]
#[must_use = "the claim a layer leaves and its claim about m: the chain must take both"]
pub struct DeferredLayer<V = F128> {
    /// The outgoing point and claim, as a checked layer leaves them.
    pub layer: VerifiedLayer<V>,
    /// The running claim at the terminal: the value of the layer's claim
    /// about `m`, `Σ_c P_x(c)·bracket_c` with `P_x(c) = m̃(p, (r_zy, c))`.
    pub value: V,
    /// The χ bracket over the eight `x` lanes (five real, three ghost
    /// zeros): the column-block table of that claim.
    pub bracket: Vec<V>,
}

morps_core::map_val!(DeferredLayer { nested layer, val value, vec bracket });

/// What [`layer_rounds`] reads: the instance and dense rounds' schedules
/// (binding order), the running claim, the slices and their χ bracket.
struct LayerRounds<V> {
    rs_h: Vec<V>,
    rs_zy: Vec<V>,
    sigma: V,
    v: Vec<V>,
    bracket: Vec<V>,
}

/// The rounds and slices every layer shares, and the χ bracket over the
/// five real lanes: the eq-stripped instance rounds, the nine dense
/// rounds, the slices ([`LayerRounds`]).
fn layer_rounds<S: Source>(src: &mut S, nu: usize, tau_h: &[S::Val], sigma0: S::Val) -> Result<LayerRounds<S::Val>, VerifyError> {
    // Compressed rounds: the dropped coefficient is reconstructed from the
    // running claim, so the sum identity holds by construction and the
    // per-round check disappears -- soundness rests on the terminal
    // identity (and the PCS opening downstream). The eq-stripped claim
    // carries q(r), not eq(tau, r) q(r), so no prefix accumulates.
    let (rs_h, sigma) = src.eq_rounds::<EqTail>("keccak layer", &tau_h[..nu], sigma0)?;
    let (rs_zy, sigma) = src.sum_rounds::<DenseTail>("keccak layer", 9, sigma)?;
    let v = src.message::<Slices>()?.to_vec();
    let bracket = chi_bracket(&v);
    Ok(LayerRounds { rs_h: rs_h.as_bound().to_vec(), rs_zy: rs_zy.as_bound().to_vec(), sigma, v, bracket })
}

/// The χ bracket per lane, `v_c + v_{c+2} + v_{c+1}·v_{c+2}`, over the five
/// slices: one product of two sent elements per lane, the layer's only
/// quadratic term, the same five whichever way the terminal is consumed.
/// The prover computes it here too, so the two cannot drift.
pub(crate) fn chi_bracket<V: Arith>(v: &[V]) -> Vec<V> {
    (0..5usize).map(|c| v[c].add(&v[(c + 2) % 5]).add(&v[(c + 1) % 5].mul(&v[(c + 2) % 5]))).collect()
}

/// The outgoing claim: the lanes folded at three squeezed `x` coordinates,
/// top bit first ([`crate::keccak::weight::lanes_at`]), as the prover does.
fn outgoing<S: Source>(src: &mut S, rs_h: &[S::Val], rs_zy: &[S::Val], v: &[S::Val]) -> VerifiedLayer<S::Val> {
    let sx = src.challenges(3);
    let out_claim = crate::keccak::weight::lanes_at(&sx, &v[..5]);
    let out_point = chi_point(rs_h, rs_zy, &sx);
    VerifiedLayer { out_point, out_claim }
}

/// The output layer's verification arithmetic in the source's domain: the
/// rounds from `γ`, the terminal identity `σ = Σ_c P_x(c)·bracket_c`
/// stated by [`Source::emit`] against the fold of the landed weight
/// `landed`, then the outgoing claim. `tau_h` is in **binding** order
/// (round `k` uses `tau_h[k]`), as for [`super::prove_layer_in`]
/// ([`crate::keccak::layout::coords_from_bound`]).
///
/// The weight is the terms a **selector sumcheck** landed
/// ([`crate::keccak::region::select`]), `W = Σ_t scale_t · π_t`, read by
/// one call on their stack ([`crate::keccak::region::select::Landed::output_call`]):
/// the five folded lanes and the round-constant offset `κ` at `rc`. The
/// call reads the lanes at the points the rounds draw, so the rounds start
/// from `γ` and the terminal adds `κ · Π_j r_j` over the nine dense rounds,
/// times the constant's scale at `tau_h` (`scale`, [`crate::keccak::live::Live::at`]):
/// a sum round carries its claim with coefficient `r`, an eq-stripped one
/// with one (`morps_core::round`), so the terminal is the same at every
/// proof.
pub fn layer_relation<S: Source>(
    src: &mut S,
    nu: usize,
    tau_h: &[S::Val],
    landed: &Landed<S::Val>,
    gamma: S::Val,
    (rc, scale): (u64, &S::Val),
) -> Result<VerifiedLayer<S::Val>, VerifyError> {
    let LayerRounds { rs_h, rs_zy, sigma, v, bracket } = layer_rounds(src, nu, tau_h, gamma)?;
    let (f, ins) = landed.output_call(&StateFold::chi(&rs_zy), rc);
    let mut pf = src.formula(&f, &ins)?;
    let kappa = pf.pop().expect("the call's sixth output");
    let carried = rs_zy.iter().skip(1).fold(rs_zy[0].clone(), |a, r| a.mul(r));
    let sigma = sigma.add(&kappa.mul(&carried).mul(scale));
    // Terminal: sigma == sum_c P_x(c)·bracket_c. char 2: `a + b` is
    // `a - b`, so this states "the residual vanishes".
    let mut term = S::Val::zero();
    for c in 0..5usize {
        term = term.add(&pf[c].mul(&bracket[c]));
    }
    src.emit(term.add(&sigma));
    Ok(outgoing(src, &rs_h, &rs_zy, &v))
}

/// A deferred layer's verification arithmetic: the same rounds, nothing
/// checked at the terminal. `sigma = Σ_c P_x(c)·bracket_c` with
/// `P_x(c) = m̃(p_J, (r_zy, c))` is a claim about `m` (column weight
/// `eq(r_zy)` on the z, y bits, this bracket on the x block; three ghost
/// lanes zero).
pub fn deferred_layer_relation<S: Source>(src: &mut S, nu: usize, tau_h: &[S::Val], sigma0: S::Val) -> Result<DeferredLayer<S::Val>, VerifyError> {
    let LayerRounds { rs_h, rs_zy, sigma, v, mut bracket } = layer_rounds(src, nu, tau_h, sigma0)?;
    bracket.extend((5..8).map(|_| S::Val::zero()));
    let layer = outgoing(src, &rs_h, &rs_zy, &v);
    Ok(DeferredLayer { layer, value: sigma, bracket })
}

/// Run the **output layer** in the handle's domain, its terminal checked
/// against the landed weight `landed` ([`layer_relation`]). At `Trace`
/// this decides nothing: it records a check.
pub fn run_layer<D: Domain>(
    v: &mut Verifier<D>,
    nu: usize,
    tau_h: &[D::Val],
    landed: &Landed<D::Val>,
    gamma: D::Val,
    rc: (u64, &D::Val),
) -> Result<VerifiedLayer<D::Val>, VerifyError> {
    // Round counts are not checked by hand: the phase cursor pins the order
    // and `close` pins the counts, in both directions.
    v.run_phase(crate::keccak::msg::LAYER, nu, |src| layer_relation(src, nu, tau_h, landed, gamma, rc))
}

/// Run an **interior layer** in whichever domain the caller's handle
/// names: its terminal deferred, its claim about `m` returned
/// ([`DeferredLayer`]) for the chain's accumulation — never checked here,
/// so a caller that drops it proves nothing about the map.
pub fn run_deferred_layer<D: Domain>(v: &mut Verifier<D>, nu: usize, tau_h: &[D::Val], sigma0: D::Val) -> Result<DeferredLayer<D::Val>, VerifyError> {
    v.run_phase(crate::keccak::msg::LAYER, nu, |src| deferred_layer_relation(src, nu, tau_h, sigma0))
}
