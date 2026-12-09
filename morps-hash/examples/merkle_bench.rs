//! Parallel Merkle build: our pipeline against the stock `sha3` crate
//! at the same tree shape. Both compute the same digests (the roots are
//! asserted equal, `docs/hash-function.md` §8), so this measures
//! implementation, not construction.
//!
//! The stock side hashes `framed(tag, payload, None)` — the
//! fresh-sponge message format of `docs/hash-function.md` §4.1 is a
//! byte string a one-shot SHA3-256 API reproduces, which is the point
//! of stating it as one.

#![allow(clippy::disallowed_methods, reason = "a test/example/bench crate: the truncating zip is allowed (clippy.toml)")]
use morps_hash::framed;
use rayon::prelude::*;
use sha3::{Digest as _, Sha3_256};
use std::time::Instant;

fn main() {
    let nu = 18usize;
    let n = 1usize << nu;
    let leaf_len = 64usize;

    let fill = |p: usize| {
        let mut buf = [0u8; 64];
        buf[..8].copy_from_slice(&(p as u64).to_le_bytes());
        buf
    };

    let t = Instant::now();
    let leaves = morps_hash::merkle::leaf_hashes(n, leaf_len, |p, h| {
        h.absorb(&fill(p));
    });
    let tree = morps_hash::merkle::tree_from_leaf_hashes(&leaves);
    let ours = t.elapsed();
    let our_root = tree[2 * n - 2];

    let t = Instant::now();
    let mut level: Vec<[u8; 32]> =
        (0..n).into_par_iter().with_min_len(128).map(|p| Sha3_256::digest(framed(morps_hash::domain::MERKLE_LEAF, &fill(p), None)).into()).collect();
    while level.len() > 1 {
        level = level
            .par_chunks(2)
            .with_min_len(256)
            .map(|pair| {
                let mut m = pair[0].to_vec();
                m.extend_from_slice(&pair[1]);
                Sha3_256::digest(framed(morps_hash::domain::MERKLE_NODE, &m, None)).into()
            })
            .collect();
    }
    let stock = t.elapsed();
    assert_eq!(our_root, level[0], "roots diverge: not FIPS-202 compatible");

    println!("parallel Merkle build, nu = {nu}, {leaf_len} B leaves, identical roots:");
    println!("  morps-hash   {:>7.1} ms", ours.as_secs_f64() * 1e3);
    println!("  sha3 crate   {:>7.1} ms", stock.as_secs_f64() * 1e3);
}
