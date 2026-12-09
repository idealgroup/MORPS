//! **The `Affine` node** (§5.2): the version rule it brings (§3.2), and its
//! refusals, one field at a time on a real file. Its five operations are
//! `tests/kinds.rs`'s, against the dense reference.

use morps_cart::affine::{Affine, AffineMap, Field, Native};
use morps_cart::{Builder, Error};
use morps_field::F128;

use crate::support::{NODE, U32S, WORDS, node_err, one, parse_err, patch, section, vector, with_file};

/// The header's minor (bytes 6..8 of the `HDR ` payload).
fn minor(bytes: &[u8]) -> u16 {
    u16::from_le_bytes([bytes[16 + 6], bytes[16 + 7]])
}

/// `offset 3, x ∈ [1, 3) at stride 9, y ∈ [0, 5) at stride 1`: 32 rows by
/// a 5-bit box.
fn map() -> Affine {
    Affine::Map(AffineMap::new(5, 3, vec![Field::range(2, 1, 3, 9), Field::new(3, 5, 1)]).unwrap())
}

fn map_file() -> Vec<u8> {
    one(|b| b.affine(&map()).unwrap(), 5, 5)
}

/// **The version rule** (§3.2): a file of v5.0's kinds is written at minor
/// 0 (its bytes are the ones it always had: `digest.rs`'s pin), a file
/// with an `Affine` node at minor 1, and a minor-0 file holding kind 13 is
/// refused as a typed error.
#[test]
fn a_file_is_written_at_the_least_minor_its_kinds_need() {
    let plain = one(|b| b.run_list(&[(0, 3, 1)]), 3, 3);
    assert_eq!(minor(&plain), 0, "a file of v5.0 kinds is minor 0");
    let affine = map_file();
    assert_eq!(minor(&affine), 1, "an Affine node makes the file minor 1");
    with_file(&affine, |a| assert_eq!(a.header.version_minor, 1));
    let mut down = affine.clone();
    down[16 + 6..16 + 8].copy_from_slice(&0u16.to_le_bytes());
    assert_eq!(node_err(&down), "a node kind newer than the file's minor");
    // A higher minor than the kinds need is still read.
    let mut up = plain.clone();
    up[16 + 6..16 + 8].copy_from_slice(&7u16.to_le_bytes());
    with_file(&up, |a| assert_eq!(a.matrices.len(), 1));
}

/// The value-generic MLE ([`morps_cart::Matrix::mle_in`]) at the field is
/// operation 4, and it refuses a body it does not cover.
#[test]
fn the_generic_mle_is_operation_four() {
    let bytes = map_file();
    with_file(&bytes, |a| {
        let m = a.matrix_named("m").unwrap();
        let (x, y) = (vector(1, 5), vector(2, 5));
        assert_eq!(m.mle_in(&Native, &x, &y).unwrap(), m.mle_at(&x, &y).unwrap());
    });
    let ids = one(|b| b.id(), 3, 3);
    with_file(&ids, |a| {
        let m = a.matrix_named("m").unwrap();
        let p = vector(3, 3);
        assert_eq!(m.mle_in(&Native, &p, &p), Err(Error::NotAffine { matrix: 0 }));
    });
}

/// Every rule of the node, broken one word at a time. The map's words are
/// `offset, (lg, lo, extent, stride)*`, `U32S` words 0..9.
#[test]
fn a_malformed_affine_node_is_refused() {
    let bad = "an affine map that is not an injective box map into its group";
    let cases: [(usize, u32, &str); 6] = [
        (4, 0, bad),                                               // field 0's stride zero
        (2, 3, bad),                                               // field 0's range [3, 3) empty
        (3, 5, bad),                                               // field 0's extent past 2^lg
        (0, 30, bad),                                              // the top cell past 32 rows
        (4, 2, bad),                                               // strides 2 and 1 over [1,3)×[0,5): not injective
        (5, 4, "an affine map whose column group is not its box"), // field 1's lg 4: a 6-bit box
    ];
    for (word, value, what) in cases {
        let mut f = map_file();
        patch(&mut f, U32S, 1, word, 0, value);
        assert_eq!(node_err(&f), what, "word {word} = {value}");
    }
    let mut flag = map_file();
    patch(&mut flag, NODE, WORDS, 0, 7, 2);
    assert_eq!(node_err(&flag), "a flag the kind does not define");
    let mut unused = map_file();
    patch(&mut unused, NODE, WORDS, 0, 3, 1);
    assert_eq!(node_err(&unused), "an unused field is not zero");
    let mut many = map_file();
    patch(&mut many, NODE, WORDS, 0, 2, 17);
    assert_eq!(node_err(&many), "an affine map with more fields than the format's bound");
    let mut past = map_file();
    patch(&mut past, NODE, WORDS, 0, 2, 3);
    assert!(matches!(parse_err(&past), Error::BadRange { .. }), "the words past the pool");
    // The walk's bounds (§5.2, `docs/affine-walk.md` §4), one a case. A
    // pair whose odd stride is as large as a u32 has two states a step: read.
    let wide = one(
        |b| {
            let a = AffineMap::new(31, 0, vec![Field::new(1, 2, 1)]).unwrap();
            b.affine(&Affine::Pair(a.clone(), a)).unwrap()
        },
        31,
        31,
    );
    let mut odd = wide.clone();
    patch(&mut odd, U32S, 1, 5, 0, (1u32 << 29) + 1);
    patch(&mut odd, U32S, 1, 6, 0, (1u32 << 29) + 1);
    with_file(&odd, |a| assert_eq!(a.matrices.len(), 1));
    // Built inside the bounds at stride one, then patched past them. Two
    // sides of one register each, 62 and 63 positions long: 125 packed bits
    // past 96.
    let side = AffineMap::new(63, 0, vec![Field::new(31, 1 << 31, 1)]).unwrap();
    let mut state = one(|b| b.affine(&Affine::Pair(side.clone(), side)).unwrap(), 63, 63);
    patch(&mut state, U32S, 1, 5, 0, (1u32 << 31) + 1);
    patch(&mut state, U32S, 1, 6, 0, (1u32 << 31) + 3);
    assert_eq!(node_err(&state), "an affine node whose walk state is past the format's bound");
    // `x ↦ (2^13 + 1)·x` over 13 bits: a carry of up to 2^13 pending.
    let mut live = one(|b| b.affine(&Affine::Map(AffineMap::new(26, 0, vec![Field::new(13, 1 << 13, 1)]).unwrap())).unwrap(), 26, 13);
    patch(&mut live, U32S, 1, 4, 0, (1u32 << 13) + 1);
    assert_eq!(node_err(&live), "an affine node whose walk holds more states than the format's bound");
    // The writer refuses a pair of two boxes.
    let mut b = Builder::new();
    let a = AffineMap::new(4, 0, vec![Field::new(2, 3, 1)]).unwrap();
    let c = AffineMap::new(4, 0, vec![Field::new(2, 4, 1)]).unwrap();
    assert!(matches!(b.affine(&Affine::Pair(a, c)), Err(Error::BadNode { what: "an affine pair whose maps do not share a box", .. })));
}

/// **A file never makes the walk panic** (§5.2): every bit of an `Affine`
/// node's words and of its record flipped, in each form, on a file the
/// walk's bounds only just admit and on small ones. A flip the reader
/// accepts is evaluated, and each matrix's extension is its entry sum.
#[test]
fn a_flipped_affine_file_is_refused_or_walked() {
    let map32 = |off, fields| AffineMap::new(31, off, fields).unwrap();
    let files = [
        map_file(),
        one(
            |b| {
                b.affine(&Affine::Pair(
                    AffineMap::new(5, 1, vec![Field::new(2, 3, 1), Field::new(2, 3, 4)]).unwrap(),
                    AffineMap::new(5, 7, vec![Field::new(2, 3, 1), Field::new(2, 3, 4)]).unwrap(),
                ))
                .unwrap()
            },
            5,
            5,
        ),
        one(
            |b| {
                b.affine(&Affine::Pair(
                    AffineMap::new(5, 0, vec![Field::new(2, 3, 1), Field::new(2, 3, 5)]).unwrap(),
                    AffineMap::new(5, 2, vec![Field::new(2, 3, 3), Field::new(2, 3, 1)]).unwrap(),
                ))
                .unwrap()
            },
            5,
            5,
        ),
        one(
            |b| {
                b.affine(&Affine::Pair(map32(3, vec![Field::new(3, 7, 1), Field::new(3, 5, 9)]), map32(0, vec![Field::new(3, 7, 77), Field::new(3, 5, 1)])))
                    .unwrap()
            },
            31,
            31,
        ),
    ];
    let (mut walked, mut refused) = (0, 0);
    for file in &files {
        let mut spans = vec![section(file, U32S), section(file, NODE)];
        spans[1].1 = 4 * WORDS;
        for (start, len) in spans {
            for bit in 0..8 * len {
                let mut f = file.clone();
                f[start + bit / 8] ^= 1 << (bit % 8);
                let aligned = morps_cart::AlignedBytes::from_slice(&f);
                let Ok(a) = morps_cart::Artifact::parse(&aligned) else {
                    refused += 1;
                    continue;
                };
                for i in 0..a.matrices.len() as u32 {
                    let m = a.matrix(i).expect("an accepted matrix resolves");
                    let (r, c) = (m.num_rows().trailing_zeros() as usize, m.num_cols().trailing_zeros() as usize);
                    let (x, y) = (vector(bit as u64, r), vector(bit as u64 + 1, c));
                    let got = m.mle_at(&x, &y).expect("an accepted matrix evaluates");
                    // The 5-bit files' entries are few enough to sum.
                    if r <= 5 && c <= 5 {
                        let eq =
                            |p: &[F128], i: u64| p.iter().enumerate().fold(F128::ONE, |acc, (k, v)| acc * if (i >> k) & 1 == 1 { *v } else { F128::ONE + *v });
                        let mut want = F128::ZERO;
                        m.walk_local(|i, j, v| want += v * eq(&x, i) * eq(&y, j)).unwrap();
                        assert_eq!(got, want, "bit {bit}");
                    }
                }
                walked += 1;
            }
        }
    }
    assert!(walked > 100 && refused > 100, "{walked} walked, {refused} refused");
}
