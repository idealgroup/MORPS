//! The workload-parameterized hash batch's shape and sponge side
//! (docs/hash-layout.md §3.1): three classes shaped like the real
//! workload — a batch of single-block hashes (Merkle-node shape), a small
//! multi-block class (column shape), a lone longer chain (cap/row shape)
//! — laid out on one instance axis, their chains resolved by
//! [`witness_states`].

use morps_iop::keccak::region::fixtures::rand_bytes;
use morps_iop::keccak::sponge::{Absorbed, HashClass, Salt, layout, witness_states};

fn workload(seed: u64) -> (Vec<HashClass>, Vec<Vec<Vec<u8>>>) {
    let classes = vec![
        HashClass { hashes: 4, payload_len: 40, tag: morps_hash::domain::MERKLE_NODE, salt: Salt::Unsalted }, // 1 block each
        HashClass { hashes: 2, payload_len: 300, tag: morps_hash::domain::MERKLE_LEAF, salt: Salt::Unsalted }, // 3 blocks each
        HashClass { hashes: 1, payload_len: 700, tag: morps_hash::domain::MERKLE_CAP, salt: Salt::Unsalted }, // 6 blocks, lone chain
    ];
    let messages: Vec<Vec<Vec<u8>>> =
        classes.iter().enumerate().map(|(ci, c)| (0..c.hashes).map(|h| rand_bytes(seed ^ ((ci as u64) << 8) ^ h as u64, c.payload_len)).collect()).collect();
    (classes, messages)
}

/// The chains the prover commits: a fresh-sponge absorb per payload,
/// under its class's domain tag.
fn absorbed(classes: &[HashClass], messages: &[Vec<Vec<u8>>]) -> Vec<Vec<Absorbed>> {
    classes.iter().zip(messages).map(|(c, ms)| ms.iter().map(|m| Absorbed::payload(c.tag, m.clone())).collect()).collect()
}

/// The digests are stock SHA3-256: a `HashClass` payload is the
/// absorbed bytes, and the sponge places 128 of them a block
/// (docs/hash-function.md §4), so the digest is SHA3-256 of the stuffed
/// string. Pinned against morps-hash.
#[test]
fn the_digests_are_sha3_of_the_framed_payloads() {
    let (classes, messages) = workload(0xC0FFEE);
    let lay = layout(&classes);
    assert_eq!(lay.nu, 5, "workload should pack into 32 instances");
    let (_, digests) = witness_states(&lay, &absorbed(&classes, &messages));
    for (ci, ms) in messages.iter().enumerate() {
        for (h, m) in ms.iter().enumerate() {
            assert_eq!(
                digests[ci][h],
                morps_hash::sha3_256(&morps_hash::framed(classes[ci].tag, m, None)),
                "class {ci} hash {h}: digest is not SHA3-256 of the stuffed message"
            );
        }
    }
}

/// **A class whose hash count is not a power of two.**
///
/// The hash axis is a cube, so the class occupies the next power of two
/// in slots, and the extra ones are committed as the ZERO STATE rather
/// than as real hashes of a canonical dummy payload: nothing about them
/// is built. Checked at three counts that pad by different amounts and
/// one that does not pad at all.
#[test]
fn a_class_need_not_have_a_power_of_two_hashes() {
    for counts in [[3usize, 5, 1], [1, 7, 2], [6, 3, 4], [4, 2, 1]] {
        let classes: Vec<HashClass> = counts
            .iter()
            .zip([40usize, 300, 700])
            .map(|(&hashes, payload_len)| HashClass { hashes, payload_len, tag: morps_hash::domain::MERKLE_LEAF, salt: Salt::Unsalted })
            .collect();
        let lay = layout(&classes);
        for (r, &want) in lay.classes.iter().zip(&counts) {
            assert_eq!(r.real, want);
            assert_eq!(r.hashes, want.next_power_of_two(), "the axis rounds around it");
        }

        let messages: Vec<Vec<Vec<u8>>> = classes
            .iter()
            .enumerate()
            .map(|(ci, c)| (0..c.hashes).map(|h| rand_bytes(0xA11C ^ ((ci as u64) << 8) ^ h as u64, c.payload_len)).collect())
            .collect();
        let (inputs, digests) = witness_states(&lay, &absorbed(&classes, &messages));
        let zero = morps_iop::keccak::State::default();
        for (r, ds) in lay.classes.iter().zip(&digests) {
            assert_eq!(ds.len(), r.real, "one digest per real hash");
            for j in 0..r.blocks {
                for h in r.real..r.hashes {
                    assert_eq!(inputs[r.instance(j, h)], zero, "a pad slot is not the zero state");
                }
            }
        }
    }
}
