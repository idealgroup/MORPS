//! Optimal PCS shape table: for each witness size 2^M bits of keccak
//! states and blowup 2^R, the best shape under
//! [`morps_pcs::Shape::search_for`] and the costs it implies.
//!
//! The model and the soundness accounting live in `morps-pcs`; this bench
//! is a table over it (`docs/pcs-interface.md` §4.1), one shape per
//! `(m, r)`.
//!
//! MS="22 24 26" RS="1 4" GRIND=16 OBJ=perms|bytes \
//!   cargo bench -p morps-snark --bench pcs_layout

#![allow(clippy::disallowed_methods, reason = "a test/example/bench crate: the truncating zip is allowed (clippy.toml)")]

use morps_pcs::{Objective, SearchOpts};

/// The plain shape the table searches: one Ligero level, no mask region.
type PlainShape = morps_pcs::Shape<morps_artifact::mode::Plain>;

fn env(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

fn list(name: &str, def: Vec<usize>) -> Vec<usize> {
    std::env::var(name).map(|s| s.split([',', ' ']).filter(|t| !t.is_empty()).map(|t| t.parse().expect("integer list")).collect()).unwrap_or(def)
}

fn main() {
    let objective = match std::env::var("OBJ").as_deref() {
        Ok("bytes") => Objective::ProofBytes,
        _ => Objective::VerifierPerms,
    };
    let base = SearchOpts { target: env("TARGET", 100) as f64, grind: env("GRIND", 16) as u32, objective, ..Default::default() };
    let ms = list("MS", vec![22, 24, 26, 28, 30, 32]);
    let rs = list("RS", vec![1, 4]);

    println!(
        "\n  PCS shape search — Johnson, {:.0}-bit target, {}-bit grind budget, minimizing {}",
        base.target,
        base.grind,
        if objective == Objective::VerifierPerms { "verifier perms" } else { "proof bytes" },
    );
    println!("  {:>3} {:>3} │ {:>9} {:>26} {:>10} {:>7} {:>6}", "m", "r", "bytes", "shape", "vh(lf/nd)", "perms", "enc");
    println!("  ────────┼──────────────────────────────────────────────────────────────────────");
    for &m in &ms {
        for &r in &rs {
            let opts = SearchOpts { rate0: Some(r), ..base.clone() };
            // Keccak's states as the search takes them: one state a unit, which a
            // row boundary may not split (`docs/pcs-interface.md` §4.2).
            let cells = morps_iop::keccak::layout::BLOCK_CELLS;
            let wit = morps_core::cs::Witness::new((1 << (m - morps_iop::keccak::layout::STATE_VARS)) * cells, cells).with_slots(0);
            let Ok(sh) = PlainShape::search_for(&wit, &opts) else {
                continue;
            };
            let c = sh.costs();
            println!(
                "  {:>3} {:>3} │ {:>7.1}K {:>26} {:>4}/{:<5} {:>7} {:>5.2}x",
                m,
                r,
                c.proof_bytes / 1024.0,
                sh.describe(),
                c.leaf_hashes,
                c.node_hashes,
                c.verifier_perms,
                c.encode_ratio,
            );
        }
    }
    println!();
    println!("  vh(lf/nd) = verifier leaf hashes / internal (path) hashes; perms = total");
    println!("  Keccak-f[1600] permutations (leaves + paths + the flat cap absorb + the S-hat");
    println!("  and u-bar absorbs + the round messages + the PoW check). enc = prover");
    println!("  encode volume per witness element.");
    println!("  Excludes the caller's own transcript hashing.");
}
