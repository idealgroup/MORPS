//! `core.linear_map` from a file: the recorded call, the resolved
//! matrix, and the native product all agree.
//!
//! The leaf is `y = M·x` for a matrix fixed by the setup and named by
//! content hash (`docs/zk-lincheck.md` §7.4). Three things have to line
//! up for that to be usable, and each could fail on its own: the leaf's
//! rows must be the matrix the emitted CART file describes, the emitted
//! matrix's hash must be the one the leaf declares (or nothing resolves),
//! and `Matrix::apply` must be `M·x` and not `xᵀ·M` (a transposed
//! emission still produces a plausible 128-vector). So this records a
//! real call over `Trace`, runs the tape with the caller naming no
//! matrix and supplying no leaf, and compares with the native `eval`.

use morps_core::F128;
use morps_core::artifact;
use morps_core::channel::Verifier;
use morps_core::sym::{Leaf, LinearMap};
use morps_core::testing::SplitMix;
use morps_core::trace::{Arg, Build, LeafCall, Tape, Trace};
use morps_core::transcript::Transcript;
use morps_core::wire::ProofReader;

use crate::support::{Scratch, kinds, read_point, setup, stream_of};
use morps_artifact::leaf::{UNTWISTED_DUALS, untwisted_duals_artifact, untwisted_duals_leaf};
use morps_cart::store::MatrixStore;
use morps_core::leaf::EvalShape;
use morps_decider::{Decider, Error, Request};
use morps_pcs::testing::{identity_artifact, identity_hash};

/// A store holding the terminal weight's map **and a decoy**, so
/// resolution has to pick by hash rather than by being handed the only
/// file there is.
///
/// The opening names one constant map, `pcs.untwisted_duals`
/// (`docs/zk-lincheck.md` §7.4), which is why the second file here is a
/// lifted identity — any matrix that is not the one being resolved will
/// do, and that is the point.
fn store_of_maps(tag: &str) -> (Scratch, MatrixStore) {
    let scratch = Scratch::new(tag);
    for (name, bytes) in [("untwisted-duals.cart", untwisted_duals_artifact()), ("identity.cart", identity_artifact(2, 3, 3).expect("a lifted identity"))] {
        std::fs::write(scratch.0.join(name), bytes).unwrap();
    }
    let store = MatrixStore::from_files(morps_decider::Dir::read(&scratch.0).expect("the directory reads").carts).unwrap();
    assert_eq!(store.len(), 2, "two distinct matrices");
    (scratch, store)
}

/// Record one call of `leaf` on `n` challenges squeezed under the label
/// `linear-map`, with the call's outputs declared as the tape's outputs — so
/// running the tape returns the product and nothing else can be responsible
/// for the answer. The vector is a challenge, so it is fixed (a deciding
/// run's inputs are only the public item its sponge absorbed); returns the
/// tape and the vector.
fn recorded_call(leaf: &dyn Leaf, n: usize) -> (Tape, Vec<F128>) {
    let mut tt = Verifier::new(b"linear-map", Trace::new(), morps_core::wire::ProofReader::new(&[]));
    let inputs = tt.challenges(n);
    let outs = tt.leaf(leaf, &inputs).expect("the map evaluates");
    for v in &outs {
        tt.domain_mut().output(v.get());
    }
    let x = Transcript::new(b"linear-map").challenges(n);
    (tt.into_domain().take_tape(), x)
}

fn random(seed: u64, n: usize) -> Vec<F128> {
    let mut rng = SplitMix(seed);
    (0..n).map(|_| rng.f128()).collect()
}

/// The decider knows the shape of `core.linear_map`, which is the whole
/// of its per-leaf knowledge about it.
#[test]
fn the_decider_has_a_shape_for_the_linear_map() {
    assert_eq!(kinds().shape("core.linear_map"), Some(EvalShape::Linear));
}

/// **The claim.** A tape that calls the leaf resolves its matrix from a
/// file and returns the native product.
///
/// The caller supplies no leaf and names no matrix: the recorder
/// interned the hash `LinearMap::matrix` declared, and the store finds
/// the file that hashes to it — and the store holds a decoy besides
/// (`store_of_maps`), so finding it is a hash lookup and not the only
/// option.
#[test]
fn a_recorded_linear_map_call_resolves_from_a_file() {
    let (_scratch, store) = store_of_maps("run");
    let decider = Decider::new(store, kinds());

    let (name, leaf) = (UNTWISTED_DUALS, untwisted_duals_leaf());
    let (tape, x) = recorded_call(&leaf, 128);

    // The recording is what it claims to be: one call, keyed by the
    // matrix the leaf declared.
    assert_eq!(tape.calls.len(), 1);
    assert_eq!(tape.calls[0].id, "core.linear_map");
    assert_eq!(tape.calls[0].param, vec![F128::from_u128(128), F128::from_u128(128)]);
    assert_eq!(tape.calls[0].outs, 128);
    assert_eq!(tape.matrices, vec![leaf.matrix().expect("a keyed call")], "{name}");

    let art = artifact::decode(&artifact::encode_tape(&tape)).expect("the artifact validates");
    assert_eq!(Decider::matrix_calls(&art.tape), vec![0], "{name}");

    let out =
        decider.run(&art, &Request { supplied: &[None] }, &mut Transcript::new(b"linear-map"), ProofReader::new(&[])).unwrap_or_else(|e| panic!("{name}: {e}"));

    assert_eq!(out, leaf.eval(&x), "{name}: the file is the matrix the leaf holds");
    assert_eq!(out.len(), 128);
}

/// A call whose `param` does not match the matrix it names is refused
/// before anything runs, with a `Shape` error — `Leaf::eval` cannot
/// fail, so a mismatch caught mid-run would read like a proof failure.
#[test]
fn a_wrong_shape_matrix_is_refused_not_applied() {
    let (_scratch, store) = store_of_maps("shape");
    let decider = Decider::new(store, kinds());

    let bad = |param: Vec<F128>, n_in: usize| {
        let nb = Build::default();
        let (reads, inputs) = read_point(&nb, n_in);
        let tape = Tape {
            msgs: n_in as u32,
            events: reads,
            calls: vec![LeafCall { id: "core.linear_map".into(), param, inputs: inputs.into_iter().map(Arg::Node).collect(), outs: 128, matrix: Some(0) }],
            outputs: vec![nb.leaf(0, 0)],
            matrices: vec![identity_hash(2, 3, 3).expect("a lifted identity")],
            dag: nb.dag(),
            ..Tape::default()
        };
        let art = artifact::decode(&artifact::encode_tape(&tape)).expect("validates");
        let x = random(7, n_in);
        decider
            .run(&art, &Request { supplied: &[None] }, &mut Transcript::new(b"linear-map"), ProofReader::new(&stream_of(&x)))
            .expect_err("the shape does not fit")
    };

    // Half the columns the matrix has.
    let err = bad(vec![F128::from_u128(64), F128::from_u128(128)], 64);
    assert!(matches!(err, Error::Shape { .. }), "{err}");
    assert!(err.to_string().contains("128 x 64"), "{err}");

    // Twice the rows.
    let err = bad(vec![F128::from_u128(128), F128::from_u128(256)], 128);
    assert!(matches!(err, Error::Shape { .. }), "{err}");

    // And a param that is not a pair of dimensions at all.
    let err = bad(vec![F128::from_u128(128)], 128);
    assert!(setup(&err).contains("[n_in, n_out]"), "{err}");
}

/// The rows the leaf holds and the matrix on disk are one object, so a
/// leaf built on the wrong hash resolves to nothing rather than to a
/// matrix that happens to be there.
#[test]
fn a_leaf_with_a_foreign_hash_resolves_to_nothing() {
    let (_scratch, store) = store_of_maps("foreign");
    let decider = Decider::new(store, kinds());

    let rows: Vec<Vec<F128>> = (0..128).map(|i| (0..128).map(|c| F128::from_u128((i * 128 + c) as u128)).collect()).collect();
    let leaf = LinearMap::new(rows, [0x5Au8; 32]).unwrap();
    let (tape, _) = recorded_call(&leaf, 128);
    let art = artifact::decode(&artifact::encode_tape(&tape)).unwrap();

    let err =
        decider.run(&art, &Request { supplied: &[None] }, &mut Transcript::new(b"linear-map"), ProofReader::new(&[])).expect_err("no file hashes to 0x5a..");
    assert_eq!(err, Error::UnknownMatrix([0x5A; 32]));
}
