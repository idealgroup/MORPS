//! **The store's two promises about a file**: a name that is a digest is
//! checked on the raw bytes before anything is parsed
//! (`docs/cart-format.md` §8), and a matrix reads the same on every call
//! from one validation.

use std::path::PathBuf;

use morps_cart::store::MatrixStore;
use morps_cart::{AlignedBytes, Artifact, file_digest};
use morps_decider::{Dir, Error};
use morps_pcs::testing::identity_artifact;

use morps_field::hex::encode as hex;

use crate::support::Scratch;

fn named(digest: &[u8; 32]) -> PathBuf {
    format!("{}.cart", hex(digest)).into()
}

fn add(path: PathBuf, bytes: &[u8]) -> Result<(), Error> {
    MatrixStore::new().add(path, AlignedBytes::from_slice(bytes)).map(drop).map_err(Error::from)
}

/// A file's own digest as its name passes, in either case; another digest
/// is refused, and refused before the parse, since the same goes for bytes
/// that do not parse; bytes that hash right but do not parse are the
/// parser's to refuse; any other name states nothing.
#[test]
fn a_digest_name_is_checked_before_the_parse() {
    let file = identity_artifact(2, 3, 3).expect("a lifted identity");
    let digest = file_digest(&file);
    let junk = b"not a CART file".as_slice();
    let junk_digest = file_digest(junk);

    add(named(&digest), &file).expect("its own digest");
    add(format!("{}.cart", hex(&digest).to_uppercase()).into(), &file).expect("its own digest, upper case");
    add("identity.cart".into(), &file).expect("a name that states nothing");

    assert_eq!(add(named(&junk_digest), &file), Err(Error::MisnamedFile { path: named(&junk_digest), found: digest }));
    assert_eq!(add(named(&digest), junk), Err(Error::MisnamedFile { path: named(&digest), found: junk_digest }));
    assert!(matches!(add(named(&junk_digest), junk), Err(Error::BadFile { .. })));
    assert!(matches!(add("junk.cart".into(), junk), Err(Error::BadFile { .. })));
}

/// A directory goes through the same check: a digest-named file whose
/// bytes were swapped does not index.
#[test]
fn a_directory_refuses_a_misnamed_file() {
    let scratch = Scratch::new("store-misnamed");
    let file = identity_artifact(2, 3, 3).expect("a lifted identity");
    let other = identity_artifact(1, 2, 10).expect("another identity");
    let path = scratch.0.join(named(&file_digest(&other)));
    std::fs::write(&path, &file).unwrap();
    let carts = Dir::read(&scratch.0).expect("the directory reads").carts;
    let refused = Error::from(MatrixStore::from_files(carts).expect_err("a misnamed file"));
    assert_eq!(refused, Error::MisnamedFile { path, found: file_digest(&file) });
}

/// Every call answers with the matrix a fresh parse finds, however often
/// it is asked, and an unknown hash is still refused by name.
#[test]
fn a_matrix_reads_the_same_on_every_call() {
    let file = identity_artifact(2, 3, 3).expect("a lifted identity");
    let bytes = AlignedBytes::from_slice(&file);
    let parsed = Artifact::parse(&bytes).expect("it parses");
    let m = parsed.matrix(0).expect("one matrix");
    let hash = m.content_hash();

    let mut store = MatrixStore::new();
    store.add(named(&file_digest(&file)), AlignedBytes::from_slice(&file)).expect("it indexes");
    let v = vec![morps_core::F128::ONE; m.num_cols() as usize];
    let want = m.apply(&v).expect("it applies");
    for _ in 0..3 {
        assert_eq!(store.with_matrix(&hash, |got| (got.content_hash(), got.apply(&v).expect("it applies"))).expect("found"), (hash, want.clone()));
    }
    assert_eq!(Error::from(store.with_matrix(&[9u8; 32], |_| ()).unwrap_err()), Error::UnknownMatrix([9u8; 32]));
}

/// **The same file indexed twice is refused**, under any second name: the
/// store answers each matrix from one file.
#[test]
fn the_same_file_twice_is_refused() {
    let file = identity_artifact(2, 3, 3).expect("a lifted identity");
    let mut store = MatrixStore::new();
    store.add("a.cart".into(), AlignedBytes::from_slice(&file)).expect("it indexes");
    let err = store.add(named(&file_digest(&file)), AlignedBytes::from_slice(&file)).map(drop).map_err(Error::from);
    assert_eq!(err, Err(Error::DuplicateFile { path: named(&file_digest(&file)), first: "a.cart".into() }));
}

/// **An entry that does not read is refused by name**, not skipped:
/// a `.cart` or `.morpsa` entry whose link leads nowhere, beside a
/// file that reads, is [`Error::Io`] naming it.
#[cfg(unix)]
#[test]
fn a_directory_refuses_an_unreadable_entry() {
    let file = identity_artifact(2, 3, 3).expect("a lifted identity");
    for name in ["dangling.cart", "dangling.morpsa"] {
        let scratch = Scratch::new("store-unreadable");
        scratch.put(&format!("{}.cart", hex(&file_digest(&file))), &file);
        std::os::unix::fs::symlink(scratch.path("nowhere"), scratch.path(name)).unwrap();
        assert!(matches!(Dir::read(scratch.dir()), Err(Error::Io { path, .. }) if path == scratch.path(name)), "{name}");
    }
}
