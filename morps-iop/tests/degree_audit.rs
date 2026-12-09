//! **The recursion budget of the Keccak chain**, measured statically.
//!
//! The companion of `morps-pcs/tests/degree_audit.rs`, on the tape that
//! carries the bulk of the work: 24 permutation layers rather than one
//! opening. The two answer different halves of the same question, and
//! they do not answer it the same way — the opening's degree comes out
//! low and its DAG barely shares, while the chain is where the
//! running-claim recovery chain runs long enough to matter.
//!
//! As there: `hidden_degree_bounds` is a **property** and must not be re-pinned
//! to make a change pass; the sizes are a **budget** and will move.

use crate::support::seeded_chain_tape;
use morps_core::audit::audit;
use morps_core::testing::rand_point_hi_first;
use morps_core::trace::Tape;

/// The chain at (ν, ℓ), traced — the construction `artifact_kat`'s
/// `chain_tape` uses, whose bytes are pinned there.
fn chain_tape(nu: usize, ell: usize) -> Tape {
    let seed = 11u64;
    seeded_chain_tape(b"audit-chain", nu, ell, seed, &rand_point_hi_first(seed, nu + 12))
}

/// The zk-IOP degree bounds hold on the chain: at most 2 in the
/// prover's messages, at most 1 in the committed cells.
///
/// The property. A failure is a change to what the verifier computes,
/// not a size regression, and must not be re-pinned away.
#[test]
fn the_zk_iop_degree_bounds_hold_on_the_chain() {
    for (nu, ell) in [(3usize, 3usize), (4, 3)] {
        let a = audit(&chain_tape(nu, ell));
        a.hidden_degree_bounds().unwrap_or_else(|e| panic!("(nu, ell) = ({nu}, {ell}): {e}"));
    }
}

/// **The degree the gate checker has to be designed against.**
///
/// Not 3. A χ terminal is a product of three things, which is where the
/// guess comes from, but `round::sum_round`'s recovery multiplies the
/// running claim by each round's challenge, and the layers compose. The
/// consequence for the circuit is structural rather than arithmetic:
/// this has to be built as layered low-degree gates with the suffix
/// products as shared wires, never by expanding the terms.
#[test]
fn the_chain_is_not_a_degree_three_circuit() {
    let a = audit(&chain_tape(3, 3));
    let w = a.worst();
    assert!(
        w.total > 3,
        "total degree {} -- if a change genuinely flattened the recovery \
         chain to 3 that is a real result: re-pin this and say so",
        w.total
    );
    assert!(w.challenge > 3, "challenge degree {}", w.challenge);
}

/// The budget, printed and pinned. `--nocapture` to read it. The tape
/// calls one leaf, the accumulation's terminal `m̃` at the landing point,
/// and declares `keccak.m` for it (`docs/transcript.md` rule 3); the output
/// layer's fold is its nodes.
#[test]
fn the_chain_tapes_recursion_budget() {
    for (nu, ell) in [(3usize, 3usize), (4, 3)] {
        let tape = chain_tape(nu, ell);
        let a = audit(&tape);
        println!("--- chain tape, (nu, ell) = ({nu}, {ell}) ---\n{a}");
        assert!(a.shared > 0, "the chain shares wires");
        assert_eq!(a.calls, vec![("level.matrix_mle".to_string(), 1)], "the chain tape calls the map's leaf");
        assert_eq!(tape.matrices, [morps_iop::keccak::cart::KECCAK_M_HASH], "it declares the map");
        assert_eq!(tape.calls[0].matrix, Some(0));
    }
}
