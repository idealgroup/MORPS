//! **The recursion budget of the PCS verifier.** `morps_core::audit` reads
//! the opening's row half, the walk every level's tape records
//! (`morps_snark::trace`), statically (`docs/tape-dag.md` §4).
//!
//! Two kinds of fact. **The compile's degree bounds are a property**
//! (`docs/zk-pads.md` §3.4): `P(x, y, z)` may be any degree in the
//! verifier-derived `x`, at most 2 in the prover's messages and at most 1 in
//! the committed cells. **The sizes are a report**, printed for a change
//! that claims to make recursion cheaper to show against; only that they
//! are nonzero is asserted.

use morps_core::audit::audit;
use morps_core::cs::lift_batch;
use morps_core::trace::Tape;

/// One zk opening of a fixed statement, traced:
/// `trace_determinism::opening_tape_of`, the claim's data lifted as
/// constants rather than tape inputs.
fn opening_tape(log_rows: usize) -> Tape {
    crate::trace_determinism::opening_tape_of(0x09E0_0001, 0x09E0_0001, 0xA11CE, log_rows, |b, v| lift_batch(b, v)).0
}

/// The zk-IOP degree bounds hold on a real opening tape.
///
/// The property, not the budget: this must not be re-pinned when the
/// numbers below move. A failure here is a soundness-relevant change to
/// what the verifier computes, not a size regression.
#[test]
fn the_zk_iop_degree_bounds_hold_on_the_opening() {
    for log_rows in [2usize, 3] {
        let a = audit(&opening_tape(log_rows));
        a.hidden_degree_bounds().unwrap_or_else(|e| panic!("log_rows = {log_rows}: {e}"));
        let w = a.worst();
        assert!(w.msg <= 2, "degree {} in messages", w.msg);
        assert!(w.z <= 1, "degree {} in committed cells", w.z);
    }
}

/// **The measurement this test exists for**: the opening's circuit is
/// not degree three.
///
/// The natural reading of the protocol gives 3 — a χ terminal is a
/// product of three things. The running-claim recovery chain
/// (`morps_core::round::sum_round`) multiplies the claim by each round's
/// challenge, and that is what lifts it. Recorded here so the gate
/// checker is designed against the real number.
#[test]
fn the_challenge_degree_is_what_makes_the_circuit_layered() {
    let a = audit(&opening_tape(2));
    let w = a.worst();
    assert!(
        w.challenge >= 4,
        "the challenge degree collapsed to {} -- if a change genuinely \
         flattened the recovery chain this is good news, re-pin it and \
         say so; if it did not, a relation stopped being recorded",
        w.challenge
    );
    // The longest challenge path ends at R3, the `Z₂` column's mask
    // constraint: its coefficient `eq(y, n_app + 2)` over `y = (λ, λ²)`,
    // here `λ·λ²` (a square counts as the one product it is), times
    // `P_g(α, n_s)` (`ν = 3`) times `eq(ξ, z2_col)` (`ν_c = 7`), times the
    // species' batching entry `eq(r'', i)`, a product of the seven `r''`
    // coordinates now the eq table is the tape's nodes: `2 + 3 + 7 + 7 =
    // 19`. An application field cell carries `λ^i` with `i ≤ n_app`, so its
    // path cannot exceed the recovery chain's. The total, 20, is the
    // terminal `μ̃(ξ)·ũ(ξ)`'s, `ũ(ξ)` one leaf output (`pcs.row_mle`). The audit prices every atom at degree one,
    // constants included, so the total and the challenge degree measure
    // different things and need not coincide.
    assert_eq!((w.total, w.challenge), (20, 19), "the opening's degree");
}

/// The size budget, printed and pinned.
///
/// **The gate count is the first number the report prints**, and it is
/// the one a recursion is priced by: `Audit::muls` counts products of
/// two non-constant operands, while multiplication by a constant of the
/// field is a linear node, a linear row, counted apart as `lins`
/// (`docs/recursion.md` §2.2). The opening has both, most constant
/// multiplications being the terminal weight's fixed 128×128 maps written
/// out, so the split is what makes the report readable rather than a
/// single number that conflates them. Nothing numeric is pinned here;
/// both counts are asserted only to be nonzero.
///
/// Run with `--nocapture` to read the report.
#[test]
fn the_opening_tapes_recursion_budget() {
    let a = audit(&opening_tape(2));
    println!("--- opening tape, log_rows = 2 ---\n{a}");

    // Sharing is the whole reason the gate count is worth measuring: a
    // tree expansion of this DAG is exponentially larger.
    assert!(a.shared > 0, "a DAG with no shared wire is a tree");
    assert!(a.muls > 0, "the opening multiplies witness by witness");
    assert!(a.lins > 0, "and combines linearly besides");
    assert!(!a.calls.is_empty(), "the opening calls leaves");
    // Every leaf call is work the circuit must reproduce or replace
    // with a committed matrix. Naming them keeps that budget visible.
    for (id, _) in &a.calls {
        assert!(id.starts_with("pcs.") || id.starts_with("core."), "unexpected leaf {id}");
    }
}
