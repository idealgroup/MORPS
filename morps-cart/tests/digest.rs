//! The file digest (§8): plain SHA3-256, reproducible with ordinary tools.
//!
//! The point of this digest is that someone holding a 32-byte reference to a
//! matrix file — a verifier artifact's matrix-table entry, say — can check it
//! with tools they already have and does not have to trust, or even run, this
//! crate. So the tests that matter are the ones that go *outside* it: a
//! hardcoded known answer anyone can reproduce, and a cross-check against a
//! second SHA3 implementation.

use std::process::Command;

use crate::support::Scratch;

use expect_test::{Expect, expect};
use morps_cart::{AlignedBytes, Artifact, Builder, Error, NttDomain, Repl, file_digest};
use morps_field::F128;

/// A fixed artifact, byte-for-byte stable: the writer is deterministic, so
/// this file and its digest are reproducible anywhere.
fn reference_file() -> Vec<u8> {
    let mut b = Builder::new();
    let rows = b.space("rows", &[("i", 2)]).unwrap();
    let cols = b.space("cols", &[("j", 3)]).unwrap();
    let wired = b.csr(
        2,
        &[
            vec![(0, F128::ONE), (7, F128::new(9, 0))],
            vec![(1, F128::ONE), (5, F128::new(9, 0))],
            vec![(2, F128::ONE), (3, F128::new(9, 0))],
            vec![(3, F128::ONE), (1, F128::new(9, 0))],
        ],
    );
    b.matrix("wired", rows, cols, &[], wired).unwrap();
    let code = b.space("codeword", &[("lane", 2), ("position", 5)]).unwrap();
    let msg = b.space("message", &[("lane", 2), ("coefficient", 3)]).unwrap();
    let ntt = b.ntt(3, 5, NttDomain::Subspace).unwrap();
    b.matrix("encode", code, msg, &[Repl { row_block: 0, col_block: 0 }], ntt).unwrap();
    b.build()
}

use morps_field::hex::encode as hex;

/// The digest of [`reference_file`].
///
/// Reproduce it without this crate:
/// ```text
/// sha3sum -a 256 reference.cart
/// openssl dgst -sha3-256 reference.cart
/// ```
///
/// A file digest covers the header, so the minor a file is written at moves
/// it; a *matrix* content hash does not.
const KNOWN: Expect = expect!["d55056decf2f090ccf55459acd969c4a976529191621df5a6d78a8f040f62a3c"];

/// The file is deterministic and its digest is the pinned value. If this
/// fails, either the writer stopped being deterministic or the bytes changed —
/// both of which invalidate every stored reference to a file built this way.
#[test]
fn the_reference_file_has_a_known_digest() {
    let a = reference_file();
    let b = reference_file();
    assert_eq!(a, b, "the writer must be deterministic");
    KNOWN.assert_eq(&hex(&file_digest(&a)));
}

/// A second SHA3-256 implementation, outside this crate and outside Rust, must
/// agree. This is the property the whole scheme rests on: the digest is not
/// "whatever `morps-cart` computes", it is the file's SHA3-256.
#[test]
fn an_independent_sha3_agrees() {
    let dir = Scratch::new("digest");
    let path = dir.path("reference.cart");
    let bytes = reference_file();
    std::fs::write(&path, &bytes).unwrap();

    let out =
        Command::new("python3").arg("-c").arg("import hashlib,sys; print(hashlib.sha3_256(open(sys.argv[1],'rb').read()).hexdigest())").arg(&path).output();

    drop(dir);

    match out {
        // No python3 on this machine: the known-answer test still pins the
        // value, so skip rather than fail.
        Err(_) => eprintln!("skipping: python3 not available"),
        Ok(out) => {
            assert!(out.status.success(), "python3 failed: {:?}", out);
            let theirs = String::from_utf8(out.stdout).unwrap().trim().to_string();
            assert_eq!(theirs, hex(&file_digest(&bytes)), "SHA3-256 disagreement");
            assert_eq!(theirs, KNOWN.data());
        }
    }
}

/// The `cart` tool prints exactly that value, and its `verify` exits nonzero
/// on a mismatch — the workflow a consumer actually runs. By hand, on the
/// same file:
///
/// ```text
/// cart digest reference.cart
/// sha3sum -a 256 reference.cart      # the same value
/// ```
#[test]
fn the_cli_prints_and_checks_the_same_digest() {
    let dir = Scratch::new("cli");
    let path = dir.path("reference.cart");
    std::fs::write(&path, reference_file()).unwrap();
    let exe = env!("CARGO_BIN_EXE_cart");

    let out = Command::new(exe).arg("digest").arg(&path).output().unwrap();
    assert!(out.status.success());
    assert_eq!(String::from_utf8(out.stdout).unwrap().trim(), KNOWN.data());

    let ok = Command::new(exe).arg("verify").arg(&path).arg(KNOWN.data()).output().unwrap();
    assert!(ok.status.success(), "verify should accept the right digest");

    let wrong = "0".repeat(64);
    let bad = Command::new(exe).arg("verify").arg(&path).arg(&wrong).output().unwrap();
    assert!(!bad.status.success(), "verify must exit nonzero on a mismatch");
}

/// `parse_verified` is the enforced form of "check the blob before using it":
/// a file that does not match its reference never becomes an `Artifact`.
#[test]
fn a_tampered_file_never_parses_under_its_reference() {
    let good = reference_file();
    let reference = file_digest(&good);

    let aligned = AlignedBytes::from_slice(&good);
    let a = Artifact::parse_verified(&aligned, &reference).expect("the real file");
    assert_eq!(a.digest(), reference);
    a.verify_digest(&reference).unwrap();

    // Flip one coefficient byte. The file stays structurally valid — it is a
    // different matrix, which is exactly the case a digest has to catch.
    let mut tampered = good.clone();
    let at = tampered.len() / 2;
    tampered[at] ^= 1;
    let ta = AlignedBytes::from_slice(&tampered);
    match Artifact::parse_verified(&ta, &reference) {
        Err(Error::DigestMismatch { expected, found }) => {
            assert_eq!(expected, reference);
            assert_ne!(found, reference);
        }
        Err(e) => panic!("expected a digest mismatch, got {e}"),
        Ok(_) => panic!("a tampered file must not parse under the original reference"),
    }

    // And the same bytes, checked after the fact, are refused too.
    if let Ok(t) = Artifact::parse(&ta) {
        assert!(matches!(t.verify_digest(&reference), Err(Error::DigestMismatch { .. })));
    }
}

/// The file digest covers names, which are metadata to the content hash.
#[test]
fn the_digest_covers_the_names_the_content_hash_does_not() {
    let file = |name: &str| {
        let mut b = Builder::new();
        let s = b.space("s", &[("i", 2)]).unwrap();
        let id = b.id();
        b.matrix(name, s, s, &[], id).unwrap();
        b.build()
    };
    let (wb, ob) = (file("here"), file("there"));
    assert_ne!(file_digest(&wb), file_digest(&ob), "names reach the file digest");

    let (wa, oa) = (AlignedBytes::from_slice(&wb), AlignedBytes::from_slice(&ob));
    let (w, o) = (Artifact::parse(&wa).unwrap(), Artifact::parse(&oa).unwrap());
    assert_eq!(w.matrix(0).unwrap().content_hash(), o.matrix(0).unwrap().content_hash(), "the matrix is the same matrix either way");
}

/// A file that fails validation still has a digest: identifying which file you
/// have is a different question from whether it is well formed.
#[test]
fn an_invalid_file_still_has_a_digest() {
    let mut broken = reference_file();
    broken[0] ^= 0xFF; // ruin the magic
    let aligned = AlignedBytes::from_slice(&broken);
    assert!(matches!(Artifact::parse(&aligned), Err(Error::SectionOutOfOrder { .. })));
    assert_ne!(file_digest(&broken), file_digest(&reference_file()));
}
