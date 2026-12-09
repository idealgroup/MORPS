//! Helpers the test files share.

use morps_field::F128;
use morps_field::testing::Xorshift;

pub use crate::scratch::Scratch;

/// A field element from one word.
pub fn f(v: u64) -> F128 {
    F128::new(v, 0)
}

/// Deterministic, non-degenerate field elements.
pub fn vector(seed: u64, len: usize) -> Vec<F128> {
    Xorshift::seeded(seed).point(len)
}

/// Byte offset of a section's payload, and its length.
pub fn section(bytes: &[u8], want: [u8; 4]) -> (usize, usize) {
    let mut off = 0usize;
    while off + 16 <= bytes.len() {
        let tag: [u8; 4] = bytes[off..off + 4].try_into().unwrap();
        let len = u64::from_le_bytes(bytes[off + 8..off + 16].try_into().unwrap()) as usize;
        if tag == want {
            return (off + 16, len);
        }
        off = (off + 16 + len).next_multiple_of(16);
    }
    panic!("section {} not found", String::from_utf8_lossy(&want));
}

/// Parse `bytes` (copied into aligned storage) and run `f` over the artifact.
pub fn with_file<R>(bytes: &[u8], f: impl FnOnce(&morps_cart::Artifact<'_>) -> R) -> R {
    let aligned = morps_cart::AlignedBytes::from_slice(bytes);
    let a = morps_cart::Artifact::parse(&aligned).expect("the file parses");
    f(&a)
}

/// What [`morps_cart::Artifact::parse`] says about `bytes`.
pub fn parse_err(bytes: &[u8]) -> morps_cart::Error {
    let aligned = morps_cart::AlignedBytes::from_slice(bytes);
    morps_cart::Artifact::parse(&aligned).expect_err("the file was accepted")
}

/// Overwrite the `u32` at record-relative word `word` of the `index`-th
/// record of `record_words` words in `tag`'s section.
pub fn patch(bytes: &mut [u8], tag: [u8; 4], record_words: usize, index: usize, word: usize, value: u32) {
    let (start, _) = section(bytes, tag);
    let at = start + 4 * (record_words * index + word);
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

/// `NODE` records are 8 words; the fields are `kind a b c d e f flags`.
pub const NODE: [u8; 4] = morps_cart::format::types::tag::NODES;
pub const WORDS: usize = 8;
pub const U32S: [u8; 4] = morps_cart::format::types::tag::U32S;

/// A file of one matrix `m`, `r` by `c` bits, of the body `build` makes.
pub fn one(build: impl FnOnce(&mut morps_cart::Builder) -> morps_cart::NodeId, r: u32, c: u32) -> Vec<u8> {
    let mut b = morps_cart::Builder::new();
    let rows = b.space("r", &[("i", r)]).unwrap();
    let cols = b.space("c", &[("j", c)]).unwrap();
    let body = build(&mut b);
    b.matrix("m", rows, cols, &[], body).unwrap();
    b.build()
}

/// The `BadNode` refusal of `bytes`.
pub fn node_err(bytes: &[u8]) -> &'static str {
    match parse_err(bytes) {
        morps_cart::Error::BadNode { what, .. } => what,
        e => panic!("expected a node refusal, got {e}"),
    }
}
