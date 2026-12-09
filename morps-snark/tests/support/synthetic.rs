//! **The synthetic family's history, proved** (`docs/public-api.md` §3.5):
//! `{A, P}` with `recursion::app::synthetic`'s applications keygen'd
//! through keygen's cache, each role's trusting and verifier setups from
//! its directory, and every step of `synthetic::history` proved by its
//! role's setup over its children's proof files, a dummy for an empty slot.
//! Shared by path by `synthetic_family.rs` and `prover_memory.rs`.

use std::sync::OnceLock;

use morps_artifact::family::RoleId;
use morps_artifact::mode::{Clear, Pads};
use morps_decider::{Decider, Expected, State};
use morps_hash::prg::ProverSeed;
use morps_pcs::SearchOpts;
use morps_snark::recursion::app::synthetic::{A, Case, P, account_rows, history, prepare_rows};
use morps_snark::recursion::cache;
use morps_snark::recursion::chain::ProofStats;
use morps_snark::recursion::finder::{FamilySpec, GroupSpec, RoleSpec, dense_search_opts, find_family};
use morps_snark::recursion::setup::{ChainProof, ProverSetup, VerifierSetup};

pub const LABEL: &[u8] = b"morps-synthetic";

/// The family's one network parameter element (`docs/network-parameters.md`
/// §2.1).
pub const N_PARAMS: usize = 1;
/// The network the history is proved under: `π_0 = 10,000`, a word in an
/// element's low eight bytes.
pub const PARAMS: [u8; 16] = 10_000u128.to_le_bytes();
/// Another network, whose proofs the history's verifiers refuse.
pub const OTHER_PARAMS: [u8; 16] = 12_000u128.to_le_bytes();

/// The family `{A, P}` at its count of network parameters.
pub fn spec<'a>(a: &'a mut RoleSpec<2, Clear>, p: &'a mut RoleSpec<1, Pads>) -> FamilySpec<'a> {
    FamilySpec::of_params(N_PARAMS).with(a).with(p)
}

pub fn seed(n: u64) -> ProverSeed {
    ProverSeed::pinned(0x5f7).child("synthetic", n)
}

/// **`{A, P}` with the synthetic applications**: `A` clear, arity 2 over
/// `(A, 1)` then `(P, 1)`; `P` padded, arity 1 over `(A, 1)`; searched
/// under `search_a` and `search_p`.
pub fn roles(search_a: SearchOpts, search_p: SearchOpts) -> (RoleSpec<2, Clear>, RoleSpec<1, Pads>) {
    let g = |role: RoleId, arity: usize| GroupSpec { role, arity };
    (RoleSpec::new(vec![g(A, 1), g(P, 1)], search_a, account_rows(), LABEL), RoleSpec::new(vec![g(A, 1)], search_p, prepare_rows(), LABEL))
}

/// A proof of the history, by its role.
pub enum Proof {
    A(Box<ChainProof<2, Clear>>),
    P(Box<ChainProof<1, Pads>>),
}

impl Proof {
    pub fn stats(&self) -> ProofStats {
        match self {
            Self::A(l) => l.stats(),
            Self::P(l) => l.stats(),
        }
    }

    pub fn a(&self) -> &ChainProof<2, Clear> {
        match self {
            Self::A(l) => l,
            Self::P(_) => panic!("a proof of P, not A"),
        }
    }

    pub fn p(&self) -> &ChainProof<1, Pads> {
        match self {
            Self::P(l) => l,
            Self::A(_) => panic!("a proof of A, not P"),
        }
    }

    pub fn child(&self) -> &morps_snark::recursion::honest::Child {
        match self {
            Self::A(l) => l.child(),
            Self::P(l) => l.child(),
        }
    }
}

pub struct Fixture {
    pub cases: Vec<Case>,
    pub fam: cache::Family,
    /// The family directory.
    pub files: cache::Files,
    pub sa: ProverSetup<2, Clear>,
    pub sp: ProverSetup<1, Pads>,
    pub va: VerifierSetup<2, Clear>,
    pub vp: VerifierSetup<1, Pads>,
    pub proofs: Vec<Proof>,
    /// Each proof's file.
    pub bytes: Vec<Vec<u8>>,
}

impl Fixture {
    /// A decider over nothing but the family directory, the family admitted.
    pub fn decider(&self) -> Decider {
        let mut d = Decider::new(cache::store_of(&self.files).expect("the store"), morps_snark::recursion::leaf_table());
        let view = cache::View::from(&self.fam);
        d.admit_family(&view.manifest.encode(), &view.artifacts).expect("the family admits");
        d
    }

    /// What a decider is told of case `n`'s proof.
    pub fn expected(&self, n: usize) -> Expected<'static> {
        Expected { label: LABEL, params: &PARAMS, state: State::Is(self.cases[n].step.state), role: self.cases[n].role }
    }
}

/// The history, every step proved over its children's files.
pub fn fixture() -> &'static Fixture {
    static F: OnceLock<Fixture> = OnceLock::new();
    F.get_or_init(|| {
        let cases = history();
        let (mut a, mut pr) = roles(dense_search_opts(), dense_search_opts());
        let t0 = std::time::Instant::now();
        let (key, outcome) = cache::keygen_family(&mut spec(&mut a, &mut pr), find_family);
        eprintln!("{{A, P}} synthetic: keygen's cache: {outcome}, {:.1} s", t0.elapsed().as_secs_f64());
        let files = cache::kept_family(&key);
        let fam = key.family;
        let sa = ProverSetup::<2, Clear>::of_family(&fam, A, &files, LABEL).and_then(|s| s.at_params(&PARAMS)).expect("A's setup");
        let sp = ProverSetup::<1, Pads>::of_family(&fam, P, &files, LABEL).and_then(|s| s.at_params(&PARAMS)).expect("P's setup");
        assert!(sa.proves(&account_rows()) && sp.proves(&prepare_rows()), "each role's rows are keygen's");
        let va = VerifierSetup::<2, Clear>::of_family(&fam, A, &files, LABEL).and_then(|v| v.at_params(&PARAMS)).expect("A's verifier setup");
        let vp = VerifierSetup::<1, Pads>::of_family(&fam, P, &files, LABEL).and_then(|v| v.at_params(&PARAMS)).expect("P's verifier setup");
        let (mut proofs, mut bytes): (Vec<Proof>, Vec<Vec<u8>>) = (Vec::new(), Vec::new());
        for (n, c) in cases.iter().enumerate() {
            let t0 = std::time::Instant::now();
            let file = |slot: usize| c.children[slot].map(|i| &bytes[i][..]);
            let seed = seed(n as u64);
            let proof = if c.role == A {
                Proof::A(Box::new(sa.prove_step_files([file(0), file(1)], &c.step, seed).unwrap_or_else(|e| panic!("{}: {e}", c.name))))
            } else {
                Proof::P(Box::new(sp.prove_step_files([file(0)], &c.step, seed).unwrap_or_else(|e| panic!("{}: {e}", c.name))))
            };
            let st = proof.stats();
            eprintln!(
                "{}: own Aux {}, verifier {} muls, {} FS blocks, proof {} B, stream {} B, {} perms; acc {:?}; prove {:.3} s",
                c.name,
                st.own_aux,
                st.verifier_muls,
                st.fs_blocks,
                st.proof_bytes,
                st.stream_bytes,
                st.verify_perms,
                st.acc,
                t0.elapsed().as_secs_f64(),
            );
            bytes.push(
                match &proof {
                    Proof::A(l) => l.file(),
                    Proof::P(l) => l.file(),
                }
                .expect("the proof writes"),
            );
            proofs.push(proof);
        }
        Fixture { cases, fam, files, sa, sp, va, vp, proofs, bytes }
    })
}

/// The index of the case named `name`.
pub fn at(name: &str) -> usize {
    fixture().cases.iter().position(|c| c.name == name).unwrap_or_else(|| panic!("no case {name}"))
}
