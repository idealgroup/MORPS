//! The chain protocol's wire format is pinned.
//!
//! The differential tests only prove the prover and verifier agree with
//! *each other*, so a change that moves both — a different sponge framing,
//! a reordered absorb, an extra length prefix — passes them silently while
//! changing every proof in existence. This test pins the actual bytes.
//! They must not move for a refactor: changing them is a deliberate
//! protocol change, re-pinned in the same commit that makes it (the pins
//! are `expect!` literals, rewritten by a run under `UPDATE_EXPECT=1`) and
//! called out in the message.

use crate::support::{native_point_chain, prove_point_chain};
use expect_test::{Expect, expect};
use morps_core::F128;
use morps_core::channel::{Message, Prover, Verifier};
use morps_core::mle::eval_bits;
use morps_core::sym::{Native, Plain};
use morps_core::testing::rand_point_hi_first;
use morps_iop::keccak::chain::{Stored, build_tables};
use morps_iop::keccak::witness::random_states;

/// Fold every field element of the proof into one value, in wire order:
/// the χ layers' and the witness layer's messages, not the accumulation's
/// scalars (`FoldScalar`, which no rider of this chain sends).
fn digest(log: &[u8], sent: &morps_core::testing::tamper::Record) -> F128 {
    let mult = F128::from_u128(0x9E37_79B9_7F4A_7C15);
    let fold = morps_sumcheck::fold::FoldScalar::TAG;
    sent.locator()
        .reads()
        .iter()
        .filter(|r| r.tag != fold)
        .flat_map(|r| (0..r.arity as usize).map(move |e| r.at + 16 * e))
        .fold(F128::ZERO, |acc, at| acc * mult + morps_core::wire::element_at(log, at))
}

#[test]
fn chain_wire_format_is_stable() {
    // (nu, ell; proof digest, witness claim, first 4 sponge bytes after verify)
    let vectors: [(usize, usize, Expect); 3] = [
        (4, 2, expect!["digest 0x2f72b1414ee1d51e478092d24797f19e, claim 0x265a65fc6686052f7fc0f1c29abcb43c, sponge [120, 93, 210, 156]"]),
        (6, 3, expect!["digest 0xc38506ec8fd4fe43ac10465bdec0862f, claim 0x00ab7dd0975cc3635b5638f411ff13db, sponge [18, 7, 150, 223]"]),
        (8, 4, expect!["digest 0x054b3877ce9c03b63d665c522c1892f9, claim 0x729ddeacfe8fc7f690209e4fffef3eca, sponge [30, 233, 27, 165]"]),
    ];

    for (nu, ell, want) in vectors {
        let n = nu + 12;
        let tables = build_tables(&random_states(1 << nu, 0xc4a1_0f0d));
        // The statement's point is `0xabad_cafe`'s, top bit first,
        // reversed into the LSB-first slot order.
        let tau: Vec<F128> = rand_point_hi_first(0xabad_cafe, n).into_iter().rev().collect();
        let gamma = eval_bits(&tables.yout, n, &tau);

        let mut tp = Prover::new(b"wirecheck", Plain);
        let (out, sent) = morps_core::testing::tamper::record(|| prove_point_chain(&mut Stored(&tables), nu, ell, &tau, gamma, &mut tp));

        let mut tv = Verifier::new(b"wirecheck", Native, morps_core::wire::ProofReader::new(tp.log()));
        let _ = native_point_chain(&mut tv, nu, &tau, gamma).expect("verify");
        let state = tv.into_parts().0.into_state();
        want.assert_eq(&format!("digest {:#034x}, claim {:#034x}, sponge {:?}", digest(tp.log(), &sent).to_u128(), out.wit_claim.to_u128(), &state[..4]));
        // A verifier that consumes the whole proof ends where the
        // prover did. This is the assertion that fails when a verifier
        // entry silently skips a phase, which is how the dropped
        // accumulation claims went unnoticed: a pinned constant only
        // says the behaviour is unchanged, this says it is complete.
        assert_eq!(state, tp.into_parts().0.into_state(), "nu={nu}: the verifier did not consume the whole transcript");
    }
}
