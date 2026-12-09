//! Keygen's files against keygen's own objects, for `app.rs` and
//! `fixed_point.rs` (included by path).

use morps_artifact::mode::Pads;
use std::sync::Arc;

use morps_snark::recursion::LevelMode;
use morps_snark::recursion::finder::{build, dense_search_opts, find};
use morps_snark::recursion::setup::{ChainProof, Key, ProverSetup};
use morps_snark::wiring::padded::AppRows;

/// **A key's artifact is what a loader admits**: its bytes decode
/// under every loader rule to the hash the key names, and encode back to
/// themselves. Emit checks the same of every artifact it writes in a debug
/// build only; this holds it at each fixture's key in every build.
///
/// # Panics
///
/// If the artifact does not decode, or names or encodes to other bytes.
pub fn assert_loader_admits<const K: usize, M: LevelMode>(key: &Key<K, M>) {
    let art = morps_artifact::artifact::Artifact::<M>::decode(&key.art.bytes).unwrap_or_else(|e| panic!("the key's artifact decodes: {e}"));
    assert_eq!(art.hash, key.art.hash, "the key names its artifact's hash");
    assert!(art.encode() == key.art.bytes, "the artifact encodes back to its bytes");
}

/// **A setup decoded from keygen's files proves what a setup of keygen's
/// own objects proves** (`docs/setup-phase.md` §3.6): `prove`'s proof under
/// each, `S` of arity `K` under `label` for the application `app` built
/// afresh at the shape [`find`] finds.
///
/// # Panics
///
/// If keygen fails, a setup does not build, or the two proofs differ.
pub fn assert_decoded_proves_as_keygen<const K: usize>(label: &[u8], app: Arc<AppRows>, prove: impl Fn(&ProverSetup<K>) -> ChainProof<K>) {
    let search = dense_search_opts();
    let found = build::<K, Pads>(&search, label, app.clone(), &find::<K, Pads>(label, &app, &search).expect("S's shape")).expect("S at its found shape");
    let (key, own) = found.key().expect("keygen's files");
    let decoded = ProverSetup::<K>::from_key(&key, label).expect("the setup from the files");
    assert!(prove(&decoded).proof() == prove(&own).proof(), "a setup decoded from keygen's files proves what keygen's own objects prove");
}
