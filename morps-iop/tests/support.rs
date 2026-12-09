//! **Byte tampers for tests that verify from a proof's stream**
//! (`docs/proof-format.md` §5.5). A test addresses a message by its byte
//! offset, which a recorded prover's sends or the verifier's phase marks
//! give (`morps_core::wire::Locator`, `morps-snark/tests/fixed_point.rs`), and moves it there.
//!
//! **The chain under a point claim** ([`prove_point_chain`],
//! [`run_point_chain`]): the chain's two entries driven from an eq-tensor
//! claim, the start a test of the chain alone takes; over seeded inputs
//! ([`prove_seeded_chain`]) and recorded ([`trace_point_chain`]).

use morps_core::F128;

/// **`stream` with element `element` of the message at byte offset `at`
/// moved by one** ([`morps_core::wire::add`]): a message named by its read
/// (`morps_core::wire::Locator`).
pub fn moved_at(stream: &[u8], at: usize, element: usize) -> Vec<u8> {
    let mut bad = stream.to_vec();
    morps_core::wire::add(&mut bad, at, element, F128::ONE);
    bad
}

/// **`stream` with `n` elements cut at byte offset `at`**: a message
/// dropped at its boundary.
pub fn cut(stream: &[u8], at: usize, n: usize) -> Vec<u8> {
    let mut out = stream.to_vec();
    out.drain(at..at + 16 * n);
    out
}

/// **`stream` with `elems` spliced in at byte offset `at`**: a message
/// added at a boundary.
pub fn spliced(stream: &[u8], at: usize, elems: &[F128]) -> Vec<u8> {
    let mut out = stream.to_vec();
    out.splice(at..at, elems.iter().flat_map(|&x| x.to_le_bytes()));
    out
}

// ------------------------------------------------- the chain under a point

use morps_core::channel::{Prover, Verifier};
use morps_core::claim::MapVal;
use morps_core::sym::{Domain, Fixed, Native, Ring, Sinks};
use morps_core::trace::{Tape, Trace, Traced};
use morps_iop::keccak::chain::{
    ChainClaim, ChainOutput, Landing, LayerTables, Riding, RidingIn, Stepped, WeightedRun, build_tables, prove_chain_with, run_chain_weighted_restated,
};
use morps_iop::keccak::prover::WitnessClaims;
use morps_iop::keccak::region::select::masked_tensor;

/// **The chain from a point claim** `γ = ỹ_out(τ)`, the prover's half:
/// [`prove_chain_with`] under the eq tensor of `τ`'s state half
/// ([`morps_iop::keccak::weight::v_tensor_masked`]), its instance half the
/// output layer's point, nothing riding the witness layer. A level drives
/// the chain from a selector-landed weight; a test of the chain alone
/// starts it here.
pub fn prove_point_chain<T: LayerTables + ?Sized, S: Sinks>(
    tables: &mut T,
    nu: usize,
    ell: usize,
    tau: &[F128],
    gamma: F128,
    ch: &mut Prover<S>,
) -> ChainOutput {
    let c = morps_iop::keccak::layout::split(tau, nu);
    let v = morps_iop::keccak::weight::v_tensor_masked(c.state);
    prove_chain_with(
        tables,
        &WitnessClaims::none(),
        &mut Riding::none(),
        nu,
        ell,
        ChainClaim { tau_h: c.instance, v: &v, gamma, live: &morps_iop::keccak::live::Live::ones(1, nu) },
        ch,
    )
}

/// **The verifier of [`prove_point_chain`]**, in whichever domain the
/// caller chose: [`run_chain_weighted_restated`] under the masked eq
/// tensor as a selector term ([`masked_tensor`]). Returns the witness claim and the
/// accumulation's output.
pub fn run_point_chain<D: Domain>(v: &mut Verifier<D>, nu: usize, tau: &[D::Val], gamma: D::Val) -> Result<WeightedRun<D::Val>, morps_core::VerifyError> {
    let c = morps_iop::keccak::layout::split(tau, nu);
    run_chain_weighted_restated(
        v,
        nu,
        c.instance,
        &masked_tensor(c.state),
        gamma,
        &WitnessClaims::none(),
        RidingIn::none(&morps_iop::keccak::live::Live::ones(1, nu)),
    )
    .map(|run| run.out)
}

/// [`run_point_chain`] at `Native` over a point claim the test hands in
/// (nothing fixes `τ` and `γ`: `assume_fixed`), its run read out.
pub fn native_point_chain(v: &mut Verifier<Native>, nu: usize, tau: &[F128], gamma: F128) -> Result<WeightedRun<F128>, morps_core::VerifyError> {
    run_point_chain(v, nu, &tau.assume_fixed(), gamma.assume_fixed()).map(|r| read_run(&r))
}

/// A Native [`WeightedRun`] read out.
pub fn read_run(run: &WeightedRun<Fixed<F128>>) -> WeightedRun<F128> {
    WeightedRun { landing: Landing { point: run.landing.point.read_out(), leaf: *run.landing.leaf }, m_fold: run.m_fold.read_out() }
}

/// **The chain proved over seeded inputs** under the point claim at
/// `tau`: the states [`morps_iop::keccak::witness::random_states`] draws at
/// `seed`, their tables stepped ([`Stepped::forward`]), and
/// `γ = ỹ_out(τ)`, which is returned.
pub fn prove_seeded_chain<S: Sinks>(nu: usize, ell: usize, seed: u64, tau: &[F128], ch: &mut Prover<S>) -> F128 {
    let states = morps_iop::keccak::witness::random_states(1 << nu, seed);
    let tables = build_tables(&states);
    let a0: Vec<_> = states.iter().map(|s| s[0]).collect();
    let gamma = morps_core::mle::eval_bits(&tables.yout, nu + morps_iop::keccak::layout::STATE_VARS, tau);
    let _ = prove_point_chain(&mut Stepped::forward(&a0, ell), nu, ell, tau, gamma, ch);
    gamma
}

/// **The chain's tape**: [`run_point_chain`] recorded over `tt`'s proof,
/// `tau` and `gamma` its inputs and the point claim it produces — the
/// landing, then the leaf — its outputs, so an interpreter returns it.
pub fn trace_point_chain<R: morps_core::trace::Reading>(mut tt: Verifier<Trace<R>>, nu: usize, tau: &[F128], gamma: F128) -> Tape {
    // The point claim is handed in: tape inputs nothing fixes.
    let tau_v: Vec<Fixed<Traced>> = tau.iter().map(|&t| morps_core::sym::assume_fixed(tt.domain_mut().input(t))).collect();
    let g = morps_core::sym::assume_fixed(tt.domain_mut().input(gamma));
    let Landing { point, leaf } = run_point_chain(&mut tt, nu, &tau_v, g).unwrap_or_else(|e| panic!("the chain at nu = {nu} records: {e}")).landing;
    let dom = tt.domain_mut();
    for v in &point {
        dom.output(v.get());
    }
    dom.output(leaf.get());
    tt.into_domain().take_tape()
}

/// **`m̃(rows, cols)` natively**: one apply of the map to the column eq
/// table, dotted with the row eq table; each point on the block cube.
pub fn map_value(rows: &[F128], cols: &[F128]) -> F128 {
    let mv = morps_iop::keccak::map::apply(&morps_field::eq_table(cols));
    morps_field::dot(&morps_field::eq_table(rows), &mv)
}

/// **The chain's tape over seeded inputs**: [`prove_seeded_chain`] under
/// `label`, recorded by [`trace_point_chain`].
pub fn seeded_chain_tape(label: &'static [u8], nu: usize, ell: usize, seed: u64, tau: &[F128]) -> Tape {
    let mut tp = Prover::new(label, morps_core::sym::Plain);
    let gamma = prove_seeded_chain(nu, ell, seed, tau, &mut tp);
    trace_point_chain(Verifier::new(label, Trace::new(), morps_core::wire::ProofReader::new(tp.log())), nu, tau, gamma)
}

/// **A χ layer's claim as the chain's output layer has it**, over the
/// states [`morps_iop::keccak::witness::random_states`] draws at `seed`: the
/// claim is on the round state `A_layer` at `tau`, the weight the masked
/// eq tensor `v` of its state half, and `sigma0 = Ã(tau) + ⟨v, rc⟩`. The
/// layer reads `w_in = m(A_{layer−1})`; `tau_h` is the instance half in
/// binding order.
pub struct OutputLayer {
    /// The layer's input table.
    pub w_in: Vec<u64>,
    /// `tau`'s instance half, in binding order (top bit first).
    pub tau_h: Vec<F128>,
    /// `tau`'s state half.
    pub tau_s: Vec<F128>,
    /// The masked eq tensor of `tau_s`.
    pub v: Vec<F128>,
    /// The incoming claim.
    pub sigma0: F128,
}

/// [`OutputLayer`] at `(nu, layer, seed)` and `tau`.
pub fn output_layer_claim(nu: usize, layer: usize, seed: u64, tau: &[F128]) -> OutputLayer {
    use morps_iop::keccak::layout::{coords_from_bound, expand_packed_plain};
    let states = morps_iop::keccak::witness::random_states(1 << nu, seed);
    let w_in = morps_iop::keccak::witness::layer_bits(&states, layer - 1);
    let a_out: Vec<u64> = states.iter().flat_map(|st| *st[layer].lanes()).collect();
    // A point is LSB-first; the layer API takes its instance block in
    // binding order (top bit first) and the weights its state half.
    let c = morps_iop::keccak::layout::split(tau, nu);
    let tau_h = coords_from_bound(c.instance);
    let tau_s = c.state.to_vec();
    let gamma = morps_core::mle::eval_bits(&expand_packed_plain(&a_out), nu + morps_iop::keccak::layout::STATE_VARS, tau);
    let v = morps_iop::keccak::weight::v_tensor_masked(&tau_s);
    let sigma0 = gamma + morps_iop::keccak::weight::rc_offset(&v, morps_hash::batch::RC[layer - 1]);
    OutputLayer { w_in, tau_h, tau_s, v, sigma0 }
}

/// Values handed in, recorded as constants: nothing fixes them.
pub fn consts(vs: &[F128]) -> Vec<Fixed<Traced>> {
    vs.iter().map(|&v| morps_core::sym::assume_fixed(Traced::from_f128(v))).collect()
}
