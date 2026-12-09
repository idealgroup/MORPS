//! Per-call cost of the sponge hash against SHA3-256 (same permutation,
//! same block count) — isolates wrapper overhead from permutation cost.

#![allow(clippy::disallowed_methods, reason = "a test/example/bench crate: the truncating zip is allowed (clippy.toml)")]
use std::time::Instant;

fn main() {
    const N: usize = 200_000;
    let (l, r) = ([7u8; 32], [9u8; 32]);
    let leaf = vec![0xABu8; 256];

    let t = Instant::now();
    let mut acc = 0u8;
    for i in 0..N {
        let mut ll = l;
        ll[0] = i as u8;
        acc ^= morps_hash::hash_node(&ll, &r)[0];
    }
    let sponge_node = t.elapsed().as_secs_f64() / N as f64;

    let t = Instant::now();
    for i in 0..N {
        let mut ll = l;
        ll[0] = i as u8;
        use sha3::{Digest, Sha3_256};
        let mut m = ll.to_vec();
        m.extend_from_slice(&r);
        let d: [u8; 32] = Sha3_256::digest(morps_hash::framed(morps_hash::domain::MERKLE_NODE, &m, None)).into();
        acc ^= d[0];
    }
    let sha3_node = t.elapsed().as_secs_f64() / N as f64;

    let t = Instant::now();
    for i in 0..N / 4 {
        let mut d = leaf.clone();
        d[0] = i as u8;
        acc ^= morps_hash::hash_leaf(&d)[0];
    }
    let sponge_leaf = t.elapsed().as_secs_f64() / (N / 4) as f64;

    let t = Instant::now();
    for i in 0..N / 4 {
        let mut d = leaf.clone();
        d[0] = i as u8;
        use sha3::{Digest, Sha3_256};
        let dg: [u8; 32] = Sha3_256::digest(morps_hash::framed(morps_hash::domain::MERKLE_LEAF, &d, None)).into();
        acc ^= dg[0];
    }
    let sha3_leaf = t.elapsed().as_secs_f64() / (N / 4) as f64;

    let t = Instant::now();
    let mut lanes = [0u64; 25];
    for _ in 0..N {
        morps_hash::permute_lanes(&mut lanes);
    }
    let perm = t.elapsed().as_secs_f64() / N as f64;

    println!("  bare permutation      {:>7.1} ns", perm * 1e9);
    println!("  node  sponge / sha3   {:>7.1} / {:>5.1} ns", sponge_node * 1e9, sha3_node * 1e9);
    println!("  leaf  sponge / sha3   {:>7.1} / {:>5.1} ns  (256 B)", sponge_leaf * 1e9, sha3_leaf * 1e9);
    std::hint::black_box(acc);
}
