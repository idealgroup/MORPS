//! The whole path: a verifier artifact, decoded, its matrix table resolved
//! against files on disk, and its matrix-context calls answered generically.
//!
//! Two claims are worth separating. The first is *arithmetic*: the generic
//! `eq(x)^T M eq(y)` over a CART file computes the same value the bespoke
//! the additive NTT's closed form computes — the evaluator the
//! query check still uses. The second is *plumbing*: given an artifact
//! whose calls carry matrix references, the decider finds the files,
//! verifies them, builds the leaves and runs the tape — with the caller
//! naming no matrix anywhere. The plumbing's call is `level.matrix_mle` on
//! the Encode matrix.

use morps_cart::store::MatrixStore;
use morps_cart::{AlignedBytes, Artifact as CartArtifact};
use morps_core::F128;
use morps_core::artifact;
use morps_core::code::OpeningCode;
use morps_core::code::{encode_matrix_artifact, encode_matrix_hash};
use morps_core::sym::Leaf;
use morps_core::trace::{Arg, Build, LeafCall, Tape};
use morps_core::transcript::Transcript;
use morps_core::wire::ProofReader;
use morps_decider::{Decider, Request};
use morps_ntt::AdditiveNttF128 as AdditiveNtt;

use crate::support::{Scratch, kinds, read_point, setup, stream_of};

fn vector(seed: u64, len: usize) -> Vec<F128> {
    morps_field::testing::Xorshift::seeded(seed).point(len)
}

/// The single-lane encoder at these dimensions, as a CART file — byte for
/// byte what `encode_matrix_hash` hashes, so the file and the hash agree by
/// construction rather than by coincidence.
fn encoder_file(log_msg: u32, log_code: u32) -> Vec<u8> {
    encode_matrix_artifact(log_msg, log_code).expect("the encoder emits")
}

/// The arithmetic claim: the file-driven evaluation *is* the encode MLE.
///
/// The additive NTT's `mle_eval` is `eq(b_e)^T E eq(b_r)` computed through the additive
/// NTT's structure; the decider computes it by left-multiplying a CART matrix by an
/// eq table. Agreeing on random points at several shapes is what says §8.2's
/// generic evaluation loses nothing.
#[test]
fn the_generic_evaluation_is_the_encode_mle() {
    for (log_msg, log_code) in [(1u32, 2u32), (2, 4), (3, 5), (4, 6)] {
        let file = encoder_file(log_msg, log_code);
        let bytes = AlignedBytes::from_slice(&file);
        let cart = CartArtifact::parse(&bytes).unwrap();
        let m = cart.matrix(0).unwrap();

        // The file really is the matrix the hash names.
        assert_eq!(m.content_hash(), encode_matrix_hash(log_msg, log_code).unwrap(), "the emitted file must be the one the leaf declares");

        let ntt = AdditiveNtt::standard_coset(log_code as usize);
        for trial in 0..6u64 {
            let b_e = vector(100 + trial, log_code as usize);
            let b_r = vector(500 + trial, log_msg as usize);
            let want = eq_e_of_code(&ntt, &b_e, &b_r, log_code as usize);
            let got = morps_decider::matrix_mle(&m, &b_e, &b_r).unwrap();
            assert_eq!(got, want, "k={log_msg} n={log_code} trial={trial}");
        }
    }
}

/// A hand-built artifact whose one call names a matrix, and whose output is
/// that call's value — so running it returns the matrix evaluation and
/// nothing else can be responsible for the answer.
fn artifact_naming(hash: [u8; 32], log_msg: u32, log_code: u32) -> Vec<u8> {
    let n_in = (log_code + log_msg) as usize;
    let nb = Build::default();
    let (reads, inputs) = read_point(&nb, n_in);
    let tape = Tape {
        msgs: n_in as u32,
        challenges: 0,
        inputs: 0,
        z_cells: 0,
        events: reads,
        marks: Vec::new(),
        calls: vec![LeafCall {
            id: "level.matrix_mle".into(),
            // [ν_rows, ν_cols]: param[0] is the split, how many inputs are
            // row variables.
            param: vec![F128::from_u128(log_code as u128), F128::from_u128(log_msg as u128)],
            inputs: inputs.iter().copied().map(Arg::Node).collect(),
            outs: 1,
            matrix: Some(0),
        }],
        checks: vec![],
        relations: Vec::new(),
        outputs: vec![nb.leaf(0, 0)],
        matrices: vec![hash],
        deferred: vec![],
        query_sets: vec![],
        dag: nb.dag(),
    };
    artifact::encode_tape(&tape)
}

/// The plumbing claim, end to end: decode, resolve against a directory of
/// files, verify, build, run — and get the value the bespoke evaluator gives.
///
/// The caller names no matrix and supplies no leaf. Everything the run needs
/// to find the encoder it consumes is in the artifact.
#[test]
fn an_artifact_runs_with_its_matrices_read_from_disk() {
    let (log_msg, log_code) = (3u32, 5u32);
    let scratch = Scratch::new("run");

    // A store with the encoder in it — and an unrelated file besides, so
    // resolution is doing something.
    std::fs::write(scratch.0.join("encoder.cart"), encoder_file(log_msg, log_code)).unwrap();
    std::fs::write(scratch.0.join("other.cart"), encoder_file(2, 3)).unwrap();
    let store = MatrixStore::from_files(morps_decider::Dir::read(&scratch.0).expect("the directory reads").carts).unwrap();
    assert_eq!(store.len(), 2);

    let hash = encode_matrix_hash(log_msg, log_code).unwrap();
    let bytes = artifact_naming(hash, log_msg, log_code);
    let art = artifact::decode(&bytes).expect("the artifact validates");
    assert_eq!(art.tape.matrices, vec![hash]);
    assert_eq!(Decider::matrix_calls(&art.tape), vec![0]);

    let decider = Decider::new(store, kinds());
    let b_e = vector(11, log_code as usize);
    let b_r = vector(12, log_msg as usize);
    let point: Vec<F128> = b_e.iter().chain(&b_r).copied().collect();

    let mut sponge = Transcript::new(b"decider-test");
    let out = decider.run(&art, &Request { supplied: &[None] }, &mut sponge, ProofReader::new(&stream_of(&point))).expect("the run succeeds");

    let ntt = AdditiveNtt::standard_coset(log_code as usize);
    assert_eq!(out, vec![eq_e_of_code(&ntt, &b_e, &b_r, log_code as usize)]);
}

/// `eq(b_e)ᵀ E eq(b_r)` through the encoder the commitment runs: the
/// zero-extended `eq(b_r)`'s codeword against `eq(b_e)`, independent of the
/// CART builtin's closed forms.
fn eq_e_of_code(ntt: &AdditiveNtt, b_e: &[F128], b_r: &[F128], log_code: usize) -> F128 {
    let mut code = vec![F128::ZERO; 1usize << log_code];
    let msg = morps_field::eq_table(b_r);
    code[..msg.len()].copy_from_slice(&msg);
    ntt.forward_transform(&mut code);
    code.iter().zip(morps_field::eq_table(b_e)).fold(F128::ZERO, |a, (&c, e)| a + c * e)
}

/// A store that does not hold the artifact's matrix says so, by hash, rather
/// than running with something else.
#[test]
fn a_missing_matrix_is_named_not_guessed() {
    let (log_msg, log_code) = (3u32, 5u32);
    let scratch = Scratch::new("missing");
    // The wrong encoder: a valid file, just not the one the artifact names.
    std::fs::write(scratch.0.join("other.cart"), encoder_file(2, 4)).unwrap();
    let store = MatrixStore::from_files(morps_decider::Dir::read(&scratch.0).expect("the directory reads").carts).unwrap();

    let hash = encode_matrix_hash(log_msg, log_code).unwrap();
    let art = artifact::decode(&artifact_naming(hash, log_msg, log_code)).unwrap();
    let decider = Decider::new(store, kinds());

    let mut sponge = Transcript::new(b"decider-test");
    let err = decider.run(&art, &Request { supplied: &[None] }, &mut sponge, ProofReader::new(&stream_of(&vector(1, 8)))).unwrap_err();
    // It names the hash it wanted, so the missing file is identifiable.
    assert_eq!(err, morps_decider::Error::UnknownMatrix(hash));
}

/// The artifact decides who answers a call. A caller that supplies a leaf for
/// a matrix-context call is refused rather than silently overriding the file.
#[test]
fn the_artifact_decides_who_answers() {
    let (log_msg, log_code) = (3u32, 5u32);
    let scratch = Scratch::new("who");
    std::fs::write(scratch.0.join("e.cart"), encoder_file(log_msg, log_code)).unwrap();
    let store = MatrixStore::from_files(morps_decider::Dir::read(&scratch.0).expect("the directory reads").carts).unwrap();
    let hash = encode_matrix_hash(log_msg, log_code).unwrap();
    let art = artifact::decode(&artifact_naming(hash, log_msg, log_code)).unwrap();
    let decider = Decider::new(store, kinds());

    struct Impostor;
    impl Leaf for Impostor {
        fn id(&self) -> &'static str {
            "level.matrix_mle"
        }
        fn eval(&self, _: &[F128]) -> Vec<F128> {
            vec![F128::ZERO]
        }
    }

    let mut sponge = Transcript::new(b"decider-test");
    let err = decider.run(&art, &Request { supplied: &[Some(&Impostor)] }, &mut sponge, ProofReader::new(&stream_of(&vector(1, 8)))).unwrap_err();
    assert!(setup(&err).contains("the artifact answers it"), "{err}");

    // And the converse: a call with no matrix reference needs a supplied leaf.
    let mut tape = art.tape;
    tape.calls[0].matrix = None;
    tape.matrices.clear();
    let plain = artifact::decode(&artifact::encode_tape(&tape)).unwrap();
    let mut sponge = Transcript::new(b"decider-test");
    let err = decider.run(&plain, &Request { supplied: &[None] }, &mut sponge, ProofReader::new(&stream_of(&vector(1, 8)))).unwrap_err();
    assert!(setup(&err).contains("needs a supplied leaf"), "{err}");
}

/// The Encode matrix a CART file carries is the one an opening's code
/// declares: `OpeningCode`'s digest is the content hash of the encoder file at the same dimensions —
/// checked directly, so a change to either side that broke the
/// correspondence would not be masked by a run agreeing for some other
/// reason.
#[test]
fn the_file_is_the_matrix_the_artifact_declares() {
    let (n_r, n_e) = (3usize, 5usize);
    let declared = morps_core::query::Code::matrix(&OpeningCode::new(n_e, n_r).expect("the encoder emits"));

    let file = encoder_file(n_r as u32, n_e as u32);
    let bytes = AlignedBytes::from_slice(&file);
    let cart = CartArtifact::parse(&bytes).unwrap();
    assert_eq!(cart.matrix(0).unwrap().content_hash(), declared);
}
