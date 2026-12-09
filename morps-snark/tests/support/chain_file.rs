//! A chain proof's file, the decider over its files, a false step's
//! refusal and a level's census line: the helpers `app.rs`,
//! `fixed_point.rs` and `synthetic_family.rs` share by path.

use morps_cart::AlignedBytes;
use morps_cart::store::MatrixStore;
use morps_decider::Decider;
use morps_snark::recursion::cache;
use morps_snark::recursion::setup::ChainProof;

/// `l`'s proof file under `label`.
pub fn file<const K: usize, M: morps_snark::recursion::LevelMode>(l: &ChainProof<K, M>, label: &[u8]) -> Vec<u8> {
    let shape = l.art().artifact().file_shape().expect("the file shape");
    let header = morps_artifact::file::Header { artifact: l.art().hash, public: l.child().public.clone(), label: label.to_vec() };
    l.child().proof().write(&header, &shape).expect("the proof writes")
}

/// The decider over `l`'s files, its artifact admitted.
pub fn decider_for<const K: usize>(l: &ChainProof<K>) -> Decider {
    let dir = cache::carts(&l.child().files).expect("the files");
    let store = MatrixStore::from_files(dir.0.into_iter().map(|(n, b)| (n.into(), AlignedBytes::from_slice(&b)))).expect("the store");
    let mut d = Decider::new(store, morps_snark::recursion::leaf_table());
    d.admit(&l.art().bytes).expect("the decider admits the artifact");
    d
}

/// `run` proves a false statement: the prover panics filling its own
/// verifier, or its proof is refused. A panic of another kind fails.
pub fn refused<const K: usize, M: morps_snark::recursion::LevelMode>(what: &str, run: impl Fn() -> ChainProof<K, M>) {
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| morps_core::honesty::dishonest(run)));
    match caught {
        Ok(l) => assert!(matches!(l.verify(), Err(morps_core::VerifyError::Reject { at: "opening", .. })), "{what} was accepted"),
        Err(p) => {
            let msg = p.downcast_ref::<String>().cloned().or(p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
            assert!(msg.contains("the child's gates"), "{what}: a panic that is no refusal: {msg}");
        }
    }
}

/// **A level's census, one line** (`docs/zk-pads.md` §12.6): its compiled
/// system (gates of the `2^{n_g}` box, terms, `|p|`, `u`'s halves), its
/// grid and layout, its block, its pads, its stream and proof, what a parent
/// spends on it (own `Aux`, gates) and its accumulator.
pub fn census_line<const K: usize, M: morps_snark::recursion::LevelMode>(l: &ChainProof<K, M>) -> String {
    let s = l.stats();
    let c = &s.compiled;
    let (stack, _) = l.child().files.system.as_ref().expect("the level's level.system");
    format!(
        "gates {:?} terms {:?} p_len {} u {:?}; level.system {:?} nonzeros {:?}; cells {:?} witness {}; block {:?}; pads {:?}; \
         stream {} B proof {} B; as a child: Aux {}; acc {:?}",
        c.gates,
        c.terms,
        c.p_len,
        c.u,
        stack.dims(),
        stack.nonzeros(),
        s.cells,
        s.witness_cells,
        s.block,
        s.pads,
        s.stream_bytes,
        s.proof_bytes,
        s.own_aux,
        s.acc
    )
}
