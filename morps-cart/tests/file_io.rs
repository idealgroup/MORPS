//! The whole loop through a real file: generate, write, read, apply.
//!
//! Every other test in this crate round-trips through memory. That leaves the
//! one path a user actually takes — a file on disk, opened later, possibly by
//! a different process — resting on the assumption that bytes are bytes. They
//! are, but the alignment requirement means reading is not quite trivial
//! (`std::fs::read` gives no alignment guarantee, which is why
//! `AlignedBytes::read_file` exists), so the loop is worth closing for real.

use crate::support::{Scratch, f, vector};
use morps_cart::format::types::tag;
use morps_cart::{AlignedBytes, Artifact, Builder, Error, Matrix, NttDomain, Repl, file_digest};
use morps_field::F128;

/// One sparse matrix and one named encoder, replicated — enough that both
/// body kinds and the replication machinery cross the disk.
fn build() -> Builder {
    let mut b = Builder::new();
    let rows = b.space("rows", &[("i", 3)]).unwrap();
    let cols = b.space("cols", &[("j", 4)]).unwrap();
    let sparse = b.csr(
        3,
        &[
            vec![(0, F128::ONE), (15, f(0x1234))],
            vec![(2, F128::ONE), (11, f(0x1234))],
            vec![(4, F128::ONE), (7, f(0x1234))],
            vec![(6, F128::ONE), (3, f(0x1234))],
            vec![(1, f(1))],
            vec![(1, f(2))],
            vec![(1, f(3))],
            vec![(1, f(4))],
        ],
    );
    b.matrix("sparse", rows, cols, &[], sparse).unwrap();

    let code = b.space("codeword", &[("lane", 2), ("position", 5)]).unwrap();
    let msg = b.space("message", &[("lane", 2), ("coefficient", 3)]).unwrap();
    let ntt = b.ntt(3, 5, NttDomain::Subspace).unwrap();
    b.matrix("encode", code, msg, &[Repl { row_block: 0, col_block: 0 }], ntt).unwrap();
    b
}

/// Everything a matrix can be asked, so two of them can be compared whole.
fn probe(m: &Matrix<'_>, seed: u64) -> (u64, u64, u64, Vec<F128>, Vec<F128>, [u8; 32]) {
    let v = vector(seed, m.num_cols() as usize);
    let r = vector(seed + 1, m.num_rows() as usize);
    (m.num_rows(), m.num_cols(), m.instances(), m.apply(&v).unwrap(), m.apply_transpose(&r).unwrap(), m.content_hash())
}

/// Generate, write, read back, and get the same matrices — same dimensions,
/// same products in both directions, same identities.
#[test]
fn a_matrix_survives_the_round_trip_through_a_file() {
    let scratch = Scratch::new("file-io-roundtrip");
    let path = scratch.path("matrices.cart");

    let b = build();
    std::fs::write(&path, b.build()).expect("write");
    assert_eq!(std::fs::read(&path).unwrap(), b.build(), "the file is the bytes");

    // In memory, for comparison.
    let memory_bytes = AlignedBytes::from_slice(&b.build());
    let in_memory = Artifact::parse(&memory_bytes).unwrap();

    // From disk, the way a consumer opens one.
    let disk_bytes = AlignedBytes::read_file(&path).expect("read");
    assert_eq!(disk_bytes.as_ptr().addr() % 16, 0, "read_file must hand back an aligned buffer, or parse refuses it");
    let from_disk = Artifact::parse(&disk_bytes).expect("parse from disk");

    assert_eq!(from_disk.digest(), in_memory.digest());
    assert_eq!(from_disk.matrices.len(), in_memory.matrices.len());
    assert_eq!(from_disk.matrices.len(), 2);

    for id in 0..2u32 {
        let (a, c) = (from_disk.matrix(id).unwrap(), in_memory.matrix(id).unwrap());
        assert_eq!(a.name().unwrap(), c.name().unwrap());
        assert_eq!(probe(&a, 40 + id as u64), probe(&c, 40 + id as u64), "matrix {id}");
    }

    // Names still resolve, so a consumer can ask for the matrix it wants
    // without knowing what order the file happens to hold them in.
    let m = from_disk.matrix_named("encode").expect("named encoder");
    assert!(m.ntt().is_some());
    assert_eq!(m.instances(), 4);
}

/// A file written once and opened twice is the same both times — the property
/// a stored reference depends on.
#[test]
fn reopening_a_file_gives_the_same_matrices() {
    let scratch = Scratch::new("file-io-reopen");
    let path = scratch.path("m.cart");
    std::fs::write(&path, build().build()).unwrap();

    let first = AlignedBytes::read_file(&path).unwrap();
    let second = AlignedBytes::read_file(&path).unwrap();
    assert_eq!(&*first, &*second);

    let (a, b) = (Artifact::parse(&first).unwrap(), Artifact::parse(&second).unwrap());
    assert_eq!(a.digest(), b.digest());
    assert_eq!(a.digest(), file_digest(&std::fs::read(&path).unwrap()));
    for id in 0..2u32 {
        assert_eq!(a.matrix(id).unwrap().content_hash(), b.matrix(id).unwrap().content_hash());
    }
}

/// An empty file, a truncated one, and a missing one all fail as errors rather
/// than panics — a reader meets these before it meets a valid file.
#[test]
fn unreadable_files_fail_cleanly() {
    let scratch = Scratch::new("file-io-bad");

    let absent = AlignedBytes::read_file(scratch.path("absent.cart")).map(drop);
    assert!(matches!(&absent, Err(e) if e.kind() == std::io::ErrorKind::NotFound), "a missing file: {absent:?}");

    let empty = scratch.path("empty.cart");
    std::fs::write(&empty, []).unwrap();
    let b = AlignedBytes::read_file(&empty).unwrap();
    let empty = Artifact::parse(&b).map(drop);
    assert!(matches!(empty, Err(Error::MissingSection { tag: tag::HEADER })), "an empty file is not an artifact: {empty:?}");

    let truncated = scratch.path("truncated.cart");
    let full = build().build();
    std::fs::write(&truncated, &full[..full.len() / 3]).unwrap();
    let t = AlignedBytes::read_file(&truncated).unwrap();
    let truncated = Artifact::parse(&t).map(drop);
    assert!(matches!(truncated, Err(Error::SectionOverrun { .. })), "a truncated file is not an artifact: {truncated:?}");
}
