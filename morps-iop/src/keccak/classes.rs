//! The child's hash workload, as classes, read off its query set: a
//! recursive verifier performs the hashes its child's verifier performs,
//! placed by [`crate::keccak::sponge`]'s
//! [`Layout`](crate::keccak::sponge::Layout) on the instance axis.
//!
//! Entry point: [`of`] reads the classes off a [`QuerySet`]
//! (`docs/lowering.md` §4.1): the leaf class (instance `j` is query `j`'s),
//! the node class ([`NODE_ABSORBED`] payload bytes, query-major, leaf level
//! first) and the transcript's one duplex class. The class order and each
//! class's hashes and blocks are (docs/hash-layout.md §3.1); the instance
//! axis and its pad slots §3. Only the inputs `X` are laid out, and a
//! fresh-sponge class reports its payload bytes only, so its block count is
//! [`Salt::blocks`] (`docs/hash-function.md` §4.1).

use morps_core::query::QuerySet;
use morps_hash::{MESSAGE_RATE, domain};

use crate::keccak::sponge::{HashClass, Salt};

/// Payload bytes `morps_hash::hash_node` places: `left(32) ‖ right(32)`
/// from byte 0 (the tag sits at rate byte 128 of the same block).
pub const NODE_ABSORBED: usize = 32 + 32;
/// Index of the path-node class in the class table and the resolved
/// `Layout::classes`: one `hash_node` per (query, path level).
///
/// **The class order is a layout choice**, stated here once: path nodes,
/// then leaves, then the transcript. It fixes every class's base on the
/// instance axis; every consumer addresses a region by these indices.
pub const PATH_NODES: usize = 0;
/// Class index of the leaf hashes: one codeword row per query.
pub const LEAVES: usize = 1;
/// Class index of the Fiat–Shamir transcript duplex (one chain of the
/// image's permutations per child). The cap is absorbed by the transcript
/// (`docs/transcript.md` §2.1) and the grind bits are lane 1 of a
/// transcript block (`docs/hash-function.md` §5.1), so neither has a class.
pub const TRANSCRIPT: usize = 2;
/// How many classes an opening has.
pub const CLASS_COUNT: usize = 3;
/// Class index of an application's hashes, after an opening's
/// [`CLASS_COUNT`] (`docs/business-logic.md` §5). A layout with an
/// application holds one more class
/// ([`crate::keccak::region::layout::HashLayout::with_application`]).
pub const APPLICATION: usize = CLASS_COUNT;
/// Payload bytes of one application hash: one block's message lanes.
pub const APP_PAYLOAD: usize = MESSAGE_RATE;

/// **The class table of one child** whose query set is `q` and whose
/// transcript runs `transcript_perms` permutations
/// (`docs/lowering.md` §4.1, rules H1–H4), in the class order
/// ([`PATH_NODES`]): the paths' node hashes, the leaves', then the
/// transcript, one duplex (a chain, not one message: the payload that
/// lands on exactly that many blocks, absorbed nowhere, tag `0`). A level
/// of several children lays one out and copies it
/// ([`crate::keccak::sponge::Layout::copies`]).
///
/// # Panics
///
/// If `transcript_perms` is zero.
pub fn of(q: &QuerySet, transcript_perms: usize) -> Vec<HashClass> {
    assert!(transcript_perms >= 1, "a chain has at least one permutation");
    let salt = if q.salted { Salt::Salted } else { Salt::Unsalted };
    vec![
        HashClass { hashes: q.queries.len() * q.path_levels(), payload_len: NODE_ABSORBED, tag: domain::MERKLE_NODE, salt: Salt::Unsalted },
        HashClass { hashes: q.queries.len(), payload_len: 16 * q.rows as usize, tag: domain::MERKLE_LEAF, salt },
        HashClass { hashes: 1, payload_len: transcript_perms * MESSAGE_RATE, tag: 0, salt: Salt::Unsalted },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use morps_hash::{DIGEST_BITS, hash_node};

    /// The preimage sizes are the hash function's: build what `hash_node`
    /// places and count it.
    #[test]
    fn the_absorbed_sizes_are_the_hashs_own() {
        let (l, r) = ([1u8; 32], [2u8; 32]);
        // The payload, from byte 0: no header in front of it.
        let mut payload = l.to_vec();
        payload.extend_from_slice(&r);
        assert_eq!(payload.len(), NODE_ABSORBED);
        // And it is one permutation, which is what makes path nodes the
        // trivial T = 1 regime: 64 bytes is half of one block's sixteen
        // payload lanes.
        let c = HashClass { hashes: 1, payload_len: NODE_ABSORBED, tag: domain::MERKLE_NODE, salt: Salt::Unsalted };
        assert_eq!(c.blocks(), 1);
        // `payload_len` is the payload on both sides, so these are the
        // same number from the same input.
        assert_eq!(c.blocks() as u64, morps_hash::hash_permutations(NODE_ABSORBED));
        // The digest it produces is the width the path matrices read.
        assert_eq!(hash_node(&l, &r).len() * 8, DIGEST_BITS);
    }
}
