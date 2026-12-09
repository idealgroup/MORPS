//! **`Affine` files for the Python reader** (`python/morpsa/test_cart.py`):
//! files with kind-13 nodes in each form and placement, the values Rust's
//! reader gives on them, and malformed ones with Rust's refusal. Written to
//! `python/fixtures/affine/` (gitignored), or to the directory named first:
//!
//! ```text
//! cargo run --release -p morps-cart --example emit_affine_fixtures [dir]
//! ```
//!
//! `expected.tsv`, one tab-separated fact a line, field elements as 32 hex
//! digits of `(hi << 64) | lo`:
//!
//! ```text
//! ok        <file>  <matrix>  <content hash hex>  <local entries "i:j" ascending, comma-separated>
//! mle       <file>  <matrix>  <x, comma-separated>  <y>  <M̃(x, y)>
//! bad       <file>  <what Rust's refusal says>
//! rust-only <file>  <what Rust's refusal says>       (refused by Rust alone; python/README.md)
//! ```

use morps_cart::affine::{Affine, AffineMap, Field};
use morps_cart::format::types::tag;
use morps_cart::{AlignedBytes, Artifact, Builder, Error, NodeId, Repl};
use morps_field::F128;
use morps_field::hex::element as hex;
use morps_field::testing::Xorshift;

/// One unreplicated matrix `m` on one-block spaces of `r` and `c` bits.
fn one(r: u32, c: u32, body: impl FnOnce(&mut Builder) -> NodeId) -> Vec<u8> {
    let mut b = Builder::new();
    let rows = b.space("r", &[("i", r)]).unwrap();
    let cols = b.space("c", &[("j", c)]).unwrap();
    let body = body(&mut b);
    b.matrix("m", rows, cols, &[], body).unwrap();
    b.build()
}

fn map(bits: usize, offset: usize, fields: Vec<Field>) -> AffineMap {
    AffineMap::new(bits, offset, fields).unwrap()
}

/// `offset 3, x ∈ [1, 3) at stride 9, y ∈ [0, 5) at stride 1`: a ragged,
/// lower-bounded Map into 32 rows, `U32S` words `offset, (lg, lo, extent,
/// stride)*` from 0.
fn map_node(b: &mut Builder) -> NodeId {
    b.affine(&Affine::Map(map(5, 3, vec![Field::range(2, 1, 3, 9), Field::new(3, 5, 1)]))).unwrap()
}

/// One map at two offsets over a ragged two-field box.
fn same_pair(b: &mut Builder) -> NodeId {
    let fields = vec![Field::new(2, 3, 1), Field::new(2, 3, 4)];
    b.affine(&Affine::Pair(map(5, 1, fields.clone()), map(5, 7, fields))).unwrap()
}

/// Two maps out of one box: strides `(1, 5)` into rows, `(3, 1)` into
/// columns.
fn wide_pair(b: &mut Builder) -> NodeId {
    b.affine(&Affine::Pair(map(5, 0, vec![Field::new(2, 3, 1), Field::new(2, 3, 5)]), map(5, 2, vec![Field::new(2, 3, 3), Field::new(2, 3, 1)]))).unwrap()
}

fn hexes(v: &[F128]) -> String {
    v.iter().map(|&x| hex(x)).collect::<Vec<_>>().join(",")
}

/// Overwrite `U32S` word `word` (or `NODE` record `rec`'s word `word`).
fn patch(bytes: &mut [u8], section: [u8; 4], at_word: usize, value: u32) {
    let mut off = 0usize;
    while off + 16 <= bytes.len() {
        let len = u64::from_le_bytes(bytes[off + 8..off + 16].try_into().unwrap()) as usize;
        if bytes[off..off + 4] == section {
            let at = off + 16 + 4 * at_word;
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
            return;
        }
        off = (off + 16 + len).next_multiple_of(16);
    }
    panic!("no section");
}

/// What Rust's reader says about a file it refuses.
fn refusal(bytes: &[u8]) -> String {
    match Artifact::parse(&AlignedBytes::from_slice(bytes)) {
        Ok(_) => panic!("a malformed file was accepted"),
        Err(Error::BadNode { what, .. }) => what.to_string(),
        Err(Error::BadRange { .. }) => "BadRange".to_string(),
        Err(e) => panic!("an unexpected refusal: {e}"),
    }
}

/// A Map inside every bound Python checks whose walk holds more than
/// `2^12` states: `x ↦ (2^13 + 1)·x` over 13 bits, the bound only the walk
/// decides. Built at stride one and patched (the builder runs the reader's
/// rules).
fn past_live_cap() -> Vec<u8> {
    let mut f = one(26, 13, |b| b.affine(&Affine::Map(map(26, 0, vec![Field::new(13, 1 << 13, 1)]))).unwrap());
    // Words: offset, (lg, lo, extent, stride).
    patch(&mut f, tag::U32S, 4, (1 << 13) + 1);
    f
}

fn main() {
    let dir = std::env::args().nth(1).unwrap_or_else(|| "python/fixtures/affine".into());
    std::fs::create_dir_all(&dir).expect("the directory");
    let mut lines: Vec<String> = Vec::new();
    let write = |name: &str, bytes: &[u8]| std::fs::write(format!("{dir}/{name}"), bytes).expect("write a file");

    // The accepted files: each form, a Sum, inside a Kron, replicated.
    let good: Vec<(&str, Vec<u8>)> = vec![
        ("map.cart", one(5, 5, map_node)),
        ("same_pair.cart", one(5, 5, same_pair)),
        ("wide_pair.cart", one(5, 5, wide_pair)),
        (
            "sum.cart",
            one(5, 5, |b| {
                let x = same_pair(b);
                let y = wide_pair(b);
                b.sum(x, y)
            }),
        ),
        ("kron.cart", {
            let mut b = Builder::new();
            let rows = b.space("r", &[("lo", 5), ("hi", 2)]).unwrap();
            let cols = b.space("c", &[("lo", 5), ("hi", 2)]).unwrap();
            let lo = map_node(&mut b);
            let hi = b.run_list(&[(0, 1, 2), (1, 2, 0)]);
            let body = b.kron(hi, lo, 1, 1);
            b.matrix("m", rows, cols, &[], body).unwrap();
            b.build()
        }),
        ("replicated.cart", {
            let mut b = Builder::new();
            let rows = b.space("r", &[("cell", 3), ("row", 5)]).unwrap();
            let cols = b.space("c", &[("cell", 3), ("col", 5)]).unwrap();
            let body = wide_pair(&mut b);
            b.matrix("m", rows, cols, &[Repl { row_block: 0, col_block: 0 }], body).unwrap();
            b.build()
        }),
    ];
    let mut rng = Xorshift::seeded(0xAFF1);
    for (name, bytes) in &good {
        write(name, bytes);
        let aligned = AlignedBytes::from_slice(bytes);
        let a = Artifact::parse(&aligned).expect("parses");
        let m = a.matrix_named("m").unwrap();
        let mut e = Vec::new();
        m.walk_local(|i, j, v| {
            assert_eq!(v, F128::ONE);
            e.push((i, j));
        })
        .unwrap();
        e.sort_unstable();
        let es: Vec<String> = e.iter().map(|(i, j)| format!("{i}:{j}")).collect();
        let h = morps_field::hex::encode(&m.content_hash());
        lines.push(format!("ok\t{name}\tm\t{h}\t{}", es.join(",")));
        let (nr, nc) = (m.num_rows().trailing_zeros() as usize, m.num_cols().trailing_zeros() as usize);
        for _ in 0..3 {
            let (x, y) = (rng.point(nr), rng.point(nc));
            lines.push(format!("mle\t{name}\tm\t{}\t{}\t{}", hexes(&x), hexes(&y), hex(m.mle_at(&x, &y).unwrap())));
        }
    }

    // The refused ones: the Map's `U32S` words, the `NODE` record's words
    // (`kind, a, b, c, d, e, f, flags`), one rule each.
    let base = || one(5, 5, map_node);
    let mut bad: Vec<(&str, Vec<u8>)> = Vec::new();
    for (name, word, value) in [
        ("bad_stride.cart", 4, 0),  // field 0's stride zero
        ("bad_range.cart", 2, 3),   // field 0's range [3, 3)
        ("bad_extent.cart", 3, 5),  // field 0's extent past 2^lg
        ("bad_corner.cart", 0, 30), // the top cell past 32 rows
        ("bad_inject.cart", 4, 2),  // strides 2 and 1 on [1,3)×[0,5): not injective
        ("bad_box.cart", 5, 4),     // field 1's lg 4: a 6-bit box on a 5-bit group
    ] {
        let mut f = base();
        patch(&mut f, tag::U32S, word, value);
        bad.push((name, f));
    }
    for (name, word, value) in [
        ("bad_flag.cart", 7, 2),    // a flag the kind does not define
        ("bad_unused.cart", 3, 1),  // field c set
        ("bad_fields.cart", 2, 17), // 17 fields
        ("bad_words.cart", 2, 3),   // three fields' words past the pool
    ] {
        let mut f = base();
        patch(&mut f, tag::NODES, word, value);
        bad.push((name, f));
    }
    let mut minor = base();
    minor[16 + 6..16 + 8].copy_from_slice(&0u16.to_le_bytes());
    bad.push(("bad_minor.cart", minor));
    // Two sides of one register each, 62 and 63 positions: a packed state
    // past 96, built at stride one and patched.
    let mut state = one(63, 63, |b| {
        let a = map(63, 0, vec![Field::new(31, 1 << 31, 1)]);
        b.affine(&Affine::Pair(a.clone(), a)).unwrap()
    });
    patch(&mut state, tag::U32S, 5, (1u32 << 31) + 1);
    patch(&mut state, tag::U32S, 6, (1u32 << 31) + 3);
    bad.push(("bad_state.cart", state));
    for (name, bytes) in &bad {
        write(name, bytes);
        lines.push(format!("bad\t{name}\t{}", refusal(bytes)));
    }
    let live = past_live_cap();
    write("rust_only_live.cart", &live);
    lines.push(format!("rust-only\trust_only_live.cart\t{}", refusal(&live)));

    lines.push(String::new());
    std::fs::write(format!("{dir}/expected.tsv"), lines.join("\n")).expect("write the index");
    println!("{} files and expected.tsv in {dir}", good.len() + bad.len() + 1);
}
