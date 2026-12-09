//! **The family `{A, P}` and its chain** (`docs/family-setup.md` §0, §2.5):
//! the roles ([`ap_roles`]), the family key through keygen's cache
//! ([`ap_key`]) and the chain's first four proofs ([`ap_chain`]), which
//! `fixed_point.rs` decides and `emit_fixtures` writes for Python.

use morps_artifact::family::RoleId;
use morps_artifact::mode::{Clear, Pads};

use crate::recursion::cache::{self, Outcome};
use crate::recursion::chain::proof_seed;
use crate::recursion::finder::{FamilyKey, FamilySpec, GroupSpec, RoleSpec, dense_search_opts, find_family};
use crate::recursion::setup::{ChainProof, ProverSetup};

/// **`{A, P}`'s roles**: role 0 `A`, clear, arity 2 over `(A, 1)` then
/// `(P, 1)`; role 1 `P`, padded, arity 1 over `(A, 1)`; no application, `A`
/// searched under `search_a` and `P` under `search_p`, both under `label`.
pub fn ap_roles(search_a: morps_pcs::SearchOpts, search_p: morps_pcs::SearchOpts, label: &[u8]) -> (RoleSpec<2, Clear>, RoleSpec<1, Pads>) {
    let g = |role: u32, arity: usize| GroupSpec { role: RoleId(role), arity };
    (RoleSpec::new(vec![g(0, 1), g(1, 1)], search_a, Default::default(), label), RoleSpec::new(vec![g(0, 1)], search_p, Default::default(), label))
}

/// **`{A, P}`'s key under `label`** through keygen's cache
/// ([`cache::keygen_family`]), at the shape [`find_family`] finds over
/// [`dense_search_opts`].
pub fn ap_key(label: &[u8]) -> (FamilyKey, Outcome) {
    let (mut a, mut p) = ap_roles(dense_search_opts(), dense_search_opts(), label);
    cache::keygen_family(&mut FamilySpec::new().with(&mut a).with(&mut p), find_family)
}

/// **The chain's first four proofs**: `A₀` over two dummies, `P₁` over
/// `A₀`, `A₂` over `(A₀, P₁)` and `P₃` over `A₂`, each over its children's
/// proof files, at the pinned seeds `0x2A00..0x2A03`.
pub struct ApChain {
    /// `A₀`.
    pub a0: ChainProof<2, Clear>,
    /// `P₁`.
    pub p1: ChainProof<1, Pads>,
    /// `A₂`, the two-group level with both children real.
    pub a2: ChainProof<2, Clear>,
    /// `P₃`.
    pub p3: ChainProof<1, Pads>,
}

/// [`ApChain`] proved by `A`'s setup `sa` and `P`'s `sp`.
///
/// # Panics
///
/// If a proof does not write, or a setup refuses its children's files.
pub fn ap_chain(sa: &ProverSetup<2, Clear>, sp: &ProverSetup<1, Pads>) -> ApChain {
    let file = |f: Result<Vec<u8>, _>| f.expect("the proof writes");
    let a0 = sa.first(&Default::default(), proof_seed(0x2A00));
    let a0f = file(a0.file());
    let p1 = sp.prove_step_files([Some(&a0f[..])], &Default::default(), proof_seed(0x2A01)).expect("P₁ over A₀");
    let p1f = file(p1.file());
    let a2 = sa.prove_step_files([Some(&a0f[..]), Some(&p1f[..])], &Default::default(), proof_seed(0x2A02)).expect("A₂ over (A₀, P₁)");
    let a2f = file(a2.file());
    let p3 = sp.prove_step_files([Some(&a2f[..])], &Default::default(), proof_seed(0x2A03)).expect("P₃ over A₂");
    ApChain { a0, p1, a2, p3 }
}
