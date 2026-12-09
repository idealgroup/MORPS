//! The workspace's Merkle trees over the crate's primitives: flat trees,
//! a streaming (multi-segment) leaf hasher, and cap commitments. Every
//! digest is a `crate::hash_leaf`-framed leaf or a [`crate::hash_node`].
//!
//! [`LeafHasher`] absorbs a leaf's segments in place (a codeword column's
//! symbols live in no contiguous buffer); a **hiding** leaf's salt rides
//! the side channel ([`LeafHasher::new_salted`], `docs/hash-function.md`
//! §4.1). Flat layout: leaves first, then each interior level, root last
//! — `2n − 1` digests for `n` leaves.

use crate::{Digest, Framed, SALT_BYTES, domain, hash_node, hash_node_pair};
#[cfg(any(test, feature = "testing"))]
use morps_field::ZipEq;
use rayon::prelude::*;

/// Streaming Merkle leaf hash: identical output to
/// `crate::hash_leaf``(concat(parts))` — or to
/// `crate::hash_leaf_salted` when a salt is given — with the parts
/// absorbed in place.
///
/// The length is declared up front because a salt is placed relative to
/// the end of the side channel ([`crate::Framed::with_salt`]); the
/// segments are checked against it. Segmentation never moves a byte
/// ([`crate::Framed`]).
pub struct LeafHasher {
    framed: Framed,
    remaining: usize,
}

impl LeafHasher {
    /// Start a plain leaf that will absorb exactly `data_len` payload
    /// bytes across its segments.
    pub fn new(data_len: usize) -> Self {
        Self { framed: Framed::new(domain::MERKLE_LEAF), remaining: data_len }
    }

    /// Start a **hiding** leaf: the same `data_len` payload bytes (the
    /// salt is not payload), with `salt` in the last two interior side
    /// lanes.
    pub fn new_salted(data_len: usize, salt: &[u8; SALT_BYTES]) -> Self {
        Self { framed: Framed::new(domain::MERKLE_LEAF).with_salt(Some(salt), data_len), remaining: data_len }
    }

    /// Absorb the next segment. Panics if the segments overrun the
    /// declared length — a caller bug, not a data condition.
    pub fn absorb(&mut self, part: &[u8]) {
        self.remaining = self.remaining.checked_sub(part.len()).expect("leaf segments exceed the declared length");
        self.framed.absorb(part);
    }

    /// The leaf digest, `crate::hash_leaf` of the concatenated
    /// segments. Panics if the segments fell short of the declared
    /// length.
    pub fn finish(self) -> Digest {
        assert_eq!(self.remaining, 0, "leaf segments short of the declared length");
        self.framed.finish()
    }
}

/// **Two [`LeafHasher`]s fed in lockstep**: segments of one length a call,
/// so the two leaves' permutations fall together and run as a pair
/// ([`crate::batch::permute_pair`]: NEON on aarch64 with SHA3, `simd128` in
/// wasm). Each digest is the one its own `LeafHasher` gives.
pub struct LeafPair(LeafHasher, LeafHasher);

impl LeafPair {
    /// Pair two leaves of one declared length (their salts may differ).
    pub fn new(a: LeafHasher, b: LeafHasher) -> Self {
        assert_eq!(a.remaining, b.remaining, "a leaf pair declares one length");
        Self(a, b)
    }

    /// Absorb the next segment of each leaf, `x` into the first and `y`
    /// into the second; the two must be of one length.
    pub fn absorb(&mut self, x: &[u8], y: &[u8]) {
        for h in [&mut self.0, &mut self.1] {
            h.remaining = h.remaining.checked_sub(x.len()).expect("leaf segments exceed the declared length");
        }
        Framed::absorb_pair(&mut self.0.framed, &mut self.1.framed, x, y);
    }

    /// Both digests, as [`LeafHasher::finish`] gives each.
    pub fn finish(self) -> [Digest; 2] {
        assert_eq!(self.0.remaining, 0, "leaf segments short of the declared length");
        Framed::finish_pair(self.0.framed, self.1.framed)
    }
}

/// Hash all leaves in parallel: `fill(p, hasher)` absorbs leaf `p`'s
/// segments (each leaf `leaf_len` payload bytes).
pub fn leaf_hashes<F>(num_leaves: usize, leaf_len: usize, fill: F) -> Vec<Digest>
where
    F: Fn(usize, &mut LeafHasher) + Sync,
{
    // Batch the rayon granularity: a leaf hash is sub-microsecond, so
    // per-leaf tasks drown in scheduler overhead.
    (0..num_leaves)
        .into_par_iter()
        .with_min_len(128)
        .map(|p| {
            let mut h = LeafHasher::new(leaf_len);
            fill(p, &mut h);
            h.finish()
        })
        .collect()
}

/// Build the flat tree from leaf hashes (parallel within each level).
pub fn tree_from_leaf_hashes(leaf_hashes: &[Digest]) -> Vec<Digest> {
    tree_with_leaves(leaf_hashes.len(), |leaves| leaves.copy_from_slice(leaf_hashes))
}

/// Build the flat tree over `num_leaves` leaves that `fill` writes straight
/// into the tree's leaf level (every one of them), so no separate leaf
/// vector is held next to the tree.
pub fn tree_with_leaves(num_leaves: usize, fill: impl FnOnce(&mut [Digest])) -> Vec<Digest> {
    assert!(num_leaves.is_power_of_two() && num_leaves > 0, "num_leaves must be a power of two");
    let mut tree = vec![[0u8; 32]; 2 * num_leaves - 1];
    fill(&mut tree[..num_leaves]);
    fold_levels(&mut tree);
    tree
}

/// **The levels above the leaves of a flat tree, folded in place**: `tree`
/// holds `2n − 1` digests, its first `n` the leaf level, already written.
/// The caller's buffer, so a small subtree's can be on the stack.
pub fn fold_levels(tree: &mut [Digest]) {
    let num_leaves = tree.len().div_ceil(2);
    // Batched rayon granularity: a pair hash is ~100ns, so per-pair tasks
    // run at serial speed. Two nodes a call, their permutations paired
    // ([`hash_node_pair`]); a level of one node (the root) alone.
    let mut read_start = 0usize;
    let mut read_len = num_leaves;
    while read_len > 1 {
        let next_len = read_len >> 1;
        let (read, rest) = tree[read_start..].split_at_mut(read_len);
        rest[..next_len].par_chunks_mut(2).zip_eq(read.par_chunks(4)).with_min_len(128).for_each(|(w, kids)| match w {
            [w0, w1] => [*w0, *w1] = hash_node_pair(&kids[0], &kids[1], &kids[2], &kids[3]),
            [w0] => *w0 = hash_node(&kids[0], &kids[1]),
            _ => unreachable!("chunks of one or two"),
        });
        read_start += read_len;
        read_len = next_len;
    }
}

/// Cap depth minimizing the verifier's hash work for a tree of
/// `num_leaves = 2^d` leaves opened at `num_queries` positions:
/// `cost(c) = blocks(2^c · 32) + q · (d − c)`: the cap's transcript
/// absorb (128 payload bytes a block, exact from four entries up) plus
/// the per-query path pair-hashes.
pub fn optimal_cap_depth(num_leaves: usize, num_queries: usize) -> usize {
    assert!(num_leaves.is_power_of_two() && num_leaves > 0);
    let d = num_leaves.trailing_zeros() as usize;
    let cost = |c: usize| crate::hash_permutations((1usize << c) * 32) as usize + num_queries * (d - c);
    (0..=d).min_by_key(|&c| cost(c)).unwrap()
}

/// The tree's interior level at `cap_depth` (root = depth 0): `2^cap_depth`
/// node hashes, left to right.
pub fn merkle_cap(tree: &[Digest], num_leaves: usize, cap_depth: usize) -> Vec<Digest> {
    assert!(num_leaves.is_power_of_two() && num_leaves > 0);
    assert_eq!(tree.len(), 2 * num_leaves - 1);
    let size = 1usize << cap_depth;
    assert!(size <= num_leaves, "cap_depth below the leaf level");
    let start = 2 * num_leaves - 2 * size;
    tree[start..start + size].to_vec()
}

/// Sibling paths from each queried leaf up to (excluding) the cap level:
/// `positions.len() · (d − cap_depth)` hashes, flat, in query order,
/// leaf-level sibling first within each path.
pub fn merkle_cap_paths(tree: &[Digest], num_leaves: usize, cap_depth: usize, positions: &[usize]) -> Vec<Digest> {
    assert!(num_leaves.is_power_of_two() && num_leaves > 0);
    assert_eq!(tree.len(), 2 * num_leaves - 1);
    let d = num_leaves.trailing_zeros() as usize;
    assert!(cap_depth <= d);
    let mut out = Vec::with_capacity(positions.len() * (d - cap_depth));
    for &pos in positions {
        debug_assert!(pos < num_leaves);
        let mut p = pos;
        let mut level_start = 0usize;
        let mut level_len = num_leaves;
        while level_len > (1usize << cap_depth) {
            out.push(tree[level_start + (p ^ 1)]);
            p >>= 1;
            level_start += level_len;
            level_len >>= 1;
        }
    }
    out
}

/// Verify a cap-based multi-open: each query's path must fold its leaf
/// hash into the matching entry of `cap`. The cap is the commitment
/// itself, so it is taken as given and not hashed; the caller binds it
/// (a level sends it on its transcript). `sorted_unique_positions` /
/// `leaf_hashes` are aligned and strictly ascending; `paths` is
/// [`merkle_cap_paths`]'s flat layout, length-checked exactly. The tests'
/// reference: a verifier checks paths in its query set
/// (`morps_core::query::check`).
#[cfg(any(test, feature = "testing"))]
pub fn verify_cap_paths(
    num_leaves: usize,
    cap_depth: usize,
    cap: &[Digest],
    sorted_unique_positions: &[usize],
    leaf_hashes: &[Digest],
    paths: &[Digest],
) -> bool {
    if !num_leaves.is_power_of_two() || num_leaves == 0 {
        return false;
    }
    let d = num_leaves.trailing_zeros() as usize;
    if cap_depth > d || cap.len() != (1usize << cap_depth) {
        return false;
    }
    if sorted_unique_positions.len() != leaf_hashes.len() {
        return false;
    }
    for (i, &p) in sorted_unique_positions.iter().enumerate() {
        if p >= num_leaves {
            return false;
        }
        if i > 0 && sorted_unique_positions[i - 1] >= p {
            return false;
        }
    }
    let path_len = d - cap_depth;
    if paths.len() != sorted_unique_positions.len() * path_len {
        return false;
    }
    for (i, (&pos, leaf)) in sorted_unique_positions.iter().zip_eq(leaf_hashes).enumerate() {
        let mut h = *leaf;
        let mut p = pos;
        for sib in &paths[i * path_len..(i + 1) * path_len] {
            h = if p & 1 == 0 { hash_node(&h, sib) } else { hash_node(sib, &h) };
            p >>= 1;
        }
        if h != cap[p] {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash_leaf;

    fn leaves(n: usize) -> Vec<Vec<u8>> {
        (0..n).map(|i| (0..48u8).map(|b| b.wrapping_mul(7) ^ i as u8).collect()).collect()
    }

    /// The streaming leaf hasher equals `hash_leaf` on the concatenation,
    /// across segmentations.
    #[test]
    fn streaming_leaf_matches_hash_leaf() {
        let _serial = crate::perm_test_read();
        let data: Vec<u8> = (0..200u8).collect();
        let whole = hash_leaf(&data);
        for cut in [1usize, 16, 100, 199] {
            let mut h = LeafHasher::new(data.len());
            h.absorb(&data[..cut]);
            h.absorb(&data[cut..]);
            assert_eq!(h.finish(), whole, "cut at {cut}");
        }
        let mut h = LeafHasher::new(data.len());
        for b in &data {
            h.absorb(std::slice::from_ref(b));
        }
        assert_eq!(h.finish(), whole, "byte-at-a-time");
    }

    /// The **salted** streaming hasher equals `hash_leaf_salted`, across
    /// segmentations, and costs the plain leaf's blocks: the salt is in
    /// the side channel, so it never moves a payload byte.
    #[test]
    fn streaming_salted_leaf_matches_hash_leaf_salted() {
        let _serial = crate::perm_test_read();
        let data: Vec<u8> = (0..1000u32).map(|i| (i * 3 + 1) as u8).collect();
        let salt: [u8; crate::SALT_BYTES] = std::array::from_fn(|i| (i as u8) ^ 0x5A);
        let whole = crate::hash_leaf_salted(&salt, &data);
        for cut in [1usize, 128, 511, 999] {
            let mut h = LeafHasher::new_salted(data.len(), &salt);
            h.absorb(&data[..cut]);
            h.absorb(&data[cut..]);
            assert_eq!(h.finish(), whole, "cut at {cut}");
        }
        assert_ne!(whole, crate::hash_leaf(&data), "the salt is absorbed");
        assert_eq!(crate::hash_permutations(data.len()), 8, "1000 bytes is 8 blocks, salted or not");
    }

    /// **A leaf pair is two leaves**: [`LeafPair`] gives each leaf the
    /// digest its own [`LeafHasher`] does — plain and salted (two salts),
    /// at lengths around the block boundaries, across segmentations.
    #[test]
    fn a_leaf_pair_is_two_leaves() {
        let _serial = crate::perm_test_read();
        let salts: [[u8; crate::SALT_BYTES]; 2] = [[0x5A; crate::SALT_BYTES], std::array::from_fn(|i| i as u8)];
        for len in [0usize, 1, 64, 127, 128, 129, 255, 256, 300, 384, 385, 1000, 2048] {
            let x: Vec<u8> = (0..len).map(|i| (i * 7 + 3) as u8).collect();
            let y: Vec<u8> = (0..len).map(|i| (i * 13 + 1) as u8).collect();
            for salted in [false, true] {
                let hasher = |k: usize| {
                    if salted { LeafHasher::new_salted(len, &salts[k]) } else { LeafHasher::new(len) }
                };
                let single = |k: usize, data: &[u8]| {
                    let mut h = hasher(k);
                    h.absorb(data);
                    h.finish()
                };
                let want = [single(0, &x), single(1, &y)];
                for cut in [0, len / 3, len / 2, len.saturating_sub(1), len] {
                    let mut pair = LeafPair::new(hasher(0), hasher(1));
                    pair.absorb(&x[..cut], &y[..cut]);
                    pair.absorb(&x[cut..], &y[cut..]);
                    assert_eq!(pair.finish(), want, "len {len}, salted {salted}, cut {cut}");
                }
            }
        }
    }

    /// **The tree's paired node hashes are the node hashes**: every level
    /// of [`tree_from_leaf_hashes`] equals a level folded by
    /// [`hash_node`] alone, from one leaf to many.
    #[test]
    fn paired_nodes_build_the_same_tree() {
        let _serial = crate::perm_test_read();
        for n in [1usize, 2, 4, 8, 64, 256] {
            let lh: Vec<Digest> = leaves(n).iter().map(|l| hash_leaf(l)).collect();
            let mut want = lh.clone();
            let mut level = lh.clone();
            while level.len() > 1 {
                level = level.chunks(2).map(|p| hash_node(&p[0], &p[1])).collect();
                want.extend_from_slice(&level);
            }
            assert_eq!(tree_from_leaf_hashes(&lh), want, "{n} leaves");
        }
    }

    /// Tree, cap, paths, verification roundtrip; tampering rejects.
    #[test]
    fn cap_roundtrip_and_tamper() {
        let _serial = crate::perm_test_read();
        let n = 64usize;
        let ls = leaves(n);
        let lh: Vec<Digest> = ls.iter().map(|l| hash_leaf(l)).collect();
        let tree = tree_from_leaf_hashes(&lh);
        assert_eq!(tree.len(), 2 * n - 1);
        for cap_depth in [0usize, 2, 4, 6] {
            let cap = merkle_cap(&tree, n, cap_depth);
            let positions = [3usize, 17, 41, 63];
            let paths = merkle_cap_paths(&tree, n, cap_depth, &positions);
            let opened: Vec<Digest> = positions.iter().map(|&p| lh[p]).collect();
            assert!(verify_cap_paths(n, cap_depth, &cap, &positions, &opened, &paths), "roundtrip at cap depth {cap_depth}");
            let mut bad = opened.clone();
            bad[1][0] ^= 1;
            assert!(!verify_cap_paths(n, cap_depth, &cap, &positions, &bad, &paths));
            if !paths.is_empty() {
                let mut badp = paths.clone();
                badp[0][0] ^= 1;
                assert!(!verify_cap_paths(n, cap_depth, &cap, &positions, &opened, &badp));
            }
            // A changed cap entry that a query's path reaches rejects. An
            // entry no query reaches is not checked here: the cap is the
            // commitment, and the caller binds it.
            let mut badc = cap.clone();
            badc[positions[0] >> (6 - cap_depth)][0] ^= 1;
            assert!(!verify_cap_paths(n, cap_depth, &badc, &positions, &opened, &paths));
        }
    }

    /// `leaf_hashes` (parallel, streaming) equals the per-leaf reference.
    #[test]
    fn parallel_leaf_hashes_match() {
        let _serial = crate::perm_test_read();
        let ls = leaves(32);
        let got = leaf_hashes(32, ls[0].len(), |p, h| h.absorb(&ls[p]));
        let want: Vec<Digest> = ls.iter().map(|l| hash_leaf(l)).collect();
        assert_eq!(got, want);
    }
}
