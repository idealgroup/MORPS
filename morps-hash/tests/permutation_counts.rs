//! Every wrapper's permutation count matches `hash_permutations` — the
//! identity the PCS cost model is built on.
//!
//! **Its own test binary, with one test function, on purpose.** The
//! permutation counter is process-global, so a test measuring a *delta*
//! needs the whole process: any other test that hashes in parallel would
//! move the counter underneath it.

#![allow(clippy::disallowed_methods, reason = "a test/example/bench crate: the truncating zip is allowed (clippy.toml)")]

use morps_hash::merkle::LeafHasher;
use morps_hash::{SALT_BYTES, hash_cap, hash_leaf, hash_leaf_salted, hash_node, hash_permutations, perm_count};

fn count(f: &dyn Fn()) -> u64 {
    let before = perm_count();
    f();
    perm_count() - before
}

/// **The argument is the payload alone** — the tag and a hiding leaf's
/// salt ride the side channel and are not in it — which is the one
/// convention `hash_permutations` counts in, checked here against what
/// the wrappers actually permute.
#[test]
fn permutation_counts_match_the_model() {
    // node: 32 + 32 = 64 payload bytes, half a block.
    assert_eq!(
        count(&|| {
            hash_node(&[1u8; 32], &[2u8; 32]);
        }),
        hash_permutations(64)
    );
    assert_eq!(hash_permutations(64), 1);
    // cap: 32 bytes an entry, the class that crosses many blocks. Four
    // entries fill a block exactly and must not cost a second.
    for entries in [1usize, 2, 3, 4, 5, 64, 256] {
        let cap = vec![[5u8; 32]; entries];
        assert_eq!(
            count(&|| {
                hash_cap(&cap);
            }),
            hash_permutations(32 * entries),
            "cap {entries}"
        );
    }
    assert_eq!(hash_permutations(32 * 4), 1, "four cap entries are one block");
    assert_eq!(hash_permutations(32 * 256), 64, "and 256 entries are sixty-four");
    // Leaves across every boundary the format has: 128 payload bytes is
    // the first message that exactly fills a block, and it must not cost
    // a second one.
    for len in [0usize, 64, 127, 128, 129, 134, 135, 136, 137, 255, 256, 257, 512, 4096] {
        let data = vec![0xABu8; len];
        assert_eq!(
            count(&|| {
                hash_leaf(&data);
            }),
            hash_permutations(len),
            "leaf len {len}"
        );
    }

    // The side lanes key off the cumulative payload position, so a
    // streamed leaf costs — and hashes — what a one-shot one does,
    // whatever the segmentation.
    for len in [0usize, 128, 129, 300] {
        let data: Vec<u8> = (0..len).map(|i| (i * 3 + 1) as u8).collect();
        let want = hash_leaf(&data);
        for cut in [0usize, 1.min(len), len / 2, len] {
            let perms = count(&|| {
                let mut h = LeafHasher::new(len);
                h.absorb(&data[..cut]);
                h.absorb(&data[cut..]);
                assert_eq!(h.finish(), want, "len {len} cut {cut}");
            });
            assert_eq!(perms, hash_permutations(len), "len {len} cut {cut}");
        }
    }

    // **A salt costs nothing**: it rides two lanes that were empty, so a
    // hiding leaf permutes exactly as often as the plain leaf of the
    // same symbols — which is why the PCS cost model no longer adds the
    // salt to the leaf length.
    let salt = [0x5Au8; SALT_BYTES];
    for len in [513usize, 1024, 1056, 4096] {
        let data: Vec<u8> = (0..len).map(|i| (i * 5 + 2) as u8).collect();
        let want = hash_leaf_salted(&salt, &data);
        assert_eq!(
            count(&|| {
                hash_leaf_salted(&salt, &data);
            }),
            hash_permutations(len)
        );
        let perms = count(&|| {
            let mut h = LeafHasher::new_salted(len, &salt);
            h.absorb(&data[..len / 3]);
            h.absorb(&data[len / 3..]);
            assert_eq!(h.finish(), want, "streamed salted leaf {len}");
        });
        assert_eq!(perms, hash_permutations(len), "salted leaf {len}");
    }
}
