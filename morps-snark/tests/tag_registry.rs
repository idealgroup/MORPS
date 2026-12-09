//! The protocol-message tag table in `docs/hash-function.md` §5 equals the
//! registry the code declares, and the registry is `Tag`.
//!
//! Three views of one registry: `Tag::ALL` as `(byte, name, arity)`; every
//! public `Message` kind's `TAG` and `ARITY`, one row per variant, so a
//! variant without a struct or a struct without a variant fails the count;
//! and the document's table, which must equal the enum, with every
//! unclaimed byte of the protocol ranges a row marked FREE (or the one row
//! reserving the tail of `0x30..=0x3F`). Claiming a spare is a doc change.
//! Which kind each byte is lives in the table (the opening's,
//! `docs/pcs-interface.md` §3.3; the system's landing, `docs/zk-pads.md` §5.8).

use std::collections::BTreeMap;
use std::fs;

use morps_core::channel::Cap;
use morps_core::channel::{ClaimedSum, Message, RoundPair, Tag};
use morps_iop::keccak::msg::{DenseTail, EqTail, Slices, WitDenseTail, WitnessLeaf};
use morps_iop::lookup_encode::cols::ColsEqTail;
use morps_iop::lookup_encode::msg::Evals;
use morps_pcs::msg::{FoldNonce, PowNonce, SHat, SHatHead, UBar};
use morps_snark::system::SystemLanding;
use morps_sumcheck::fold::FoldScalar;
use morps_sumcheck::hadamard::GateRound;
use morps_sumcheck::linrows::Scalar;

const DOC: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../docs/hash-function.md");

/// tag → (kind name, arity)
type Registry = BTreeMap<u8, (String, usize)>;

/// The two protocol-message ranges, as the document states them.
const RANGES: [std::ops::RangeInclusive<u8>; 2] = [0x04..=0x0F, 0x30..=0x3F];

fn from_enum() -> Registry {
    Tag::ALL.iter().map(|&t| (t as u8, (t.name().to_string(), t.arity()))).collect()
}

/// One row per variant, through the struct that implements it.
///
/// The `match` has no wildcard arm, so a new `Tag` variant without a
/// struct row here does not compile. The rows are visited through
/// `Tag::ALL`; that `ALL` holds every declared variant is
/// [`all_is_every_declared_variant`]'s job.
fn typed() -> Registry {
    fn row<M: Message>(tag: Tag, reg: &mut Registry) {
        assert_eq!(M::TAG, tag as u8, "{}: struct tag is not its variant's byte", tag.name());
        assert_eq!(M::ARITY, tag.arity(), "{}: struct arity is not the registry's", tag.name());
        let prev = reg.insert(M::TAG, (tag.name().to_string(), M::ARITY));
        assert!(prev.is_none(), "tag {:#04x} declared twice", M::TAG);
    }
    fn typed_row(t: Tag, reg: &mut Registry) {
        match t {
            Tag::EqTail => row::<EqTail>(t, reg),
            Tag::DenseTail => row::<DenseTail>(t, reg),
            Tag::Slices => row::<Slices>(t, reg),
            Tag::ColsEqTail => row::<ColsEqTail>(t, reg),
            Tag::WitDenseTail => row::<WitDenseTail>(t, reg),
            Tag::WitnessLeaf => row::<WitnessLeaf>(t, reg),
            Tag::Evals => row::<Evals>(t, reg),
            Tag::GateRound => row::<GateRound>(t, reg),
            Tag::RoundPair => row::<RoundPair>(t, reg),
            Tag::Scalar => row::<Scalar>(t, reg),
            Tag::FoldScalar => row::<FoldScalar>(t, reg),
            Tag::ClaimedSum => row::<ClaimedSum>(t, reg),
            Tag::SHat => row::<SHat>(t, reg),
            Tag::SHatHead => row::<SHatHead>(t, reg),
            Tag::UBar => row::<UBar>(t, reg),
            Tag::PowNonce => row::<PowNonce>(t, reg),
            Tag::Cap => row::<Cap>(t, reg),
            Tag::FoldNonce => row::<FoldNonce>(t, reg),
            Tag::AxisTail => row::<morps_iop::lookup_encode::query::AxisTail>(t, reg),
            Tag::SystemLanding => row::<SystemLanding>(t, reg),
            Tag::SampleAnswers => row::<morps_core::cs::SampleAnswers>(t, reg),
        }
    }
    let mut reg = Registry::new();
    for &t in Tag::ALL {
        typed_row(t, &mut reg);
    }
    assert_eq!(reg.len(), Tag::ALL.len(), "a variant listed twice in Tag::ALL");
    reg
}

/// **`Tag::ALL` is every variant the enum declares**, read off the
/// declaration itself.
///
/// Every other view here starts from `ALL`, `from_u8` or a hand-written
/// list, so a variant declared in the enum and left out of all three
/// passed them all: `0x0B`'s first kind did, with the document still
/// listing `0x0B` as FREE. The declaration is the one list nobody can
/// forget to extend, so it is parsed here and held equal to `ALL`.
#[test]
fn all_is_every_declared_variant() {
    const SRC: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../morps-core/src/channel.rs");
    let src = fs::read_to_string(SRC).unwrap();
    let body = src.split_once("pub enum Tag {").and_then(|(_, rest)| rest.split_once("\n    }\n}\n")).expect("the Tag registry table").0;
    // Rows read `Name = 0xTT, arity;`.
    let declared: BTreeMap<u8, String> = body
        .lines()
        .map(str::trim)
        .filter(|l| !l.starts_with("//"))
        .filter_map(|l| {
            let (name, rest) = l.strip_suffix(';')?.split_once(" = ")?;
            let (byte, _arity) = rest.split_once(", ")?;
            Some((u8::from_str_radix(byte.strip_prefix("0x")?, 16).ok()?, name.to_string()))
        })
        .collect();
    let listed: BTreeMap<u8, String> = Tag::ALL.iter().map(|&t| (t as u8, t.name().to_string())).collect();
    assert!(!declared.is_empty(), "no variant parsed from the declaration");
    assert_eq!(declared, listed, "the enum declares a variant Tag::ALL leaves out, or the reverse");
}

/// The §5 message table: `| \`0xTT\` | \`Name\` | N | ... |` rows, the tags
/// whose row is marked FREE, and the reserved range's row (`0x30`–`0x3F`).
fn documented() -> (Registry, Vec<u8>, Vec<u8>) {
    let mut reg = Registry::new();
    let mut free = Vec::new();
    let mut reserved = Vec::new();
    for line in fs::read_to_string(DOC).unwrap().lines() {
        let cells: Vec<&str> = line.split('|').map(str::trim).collect();
        // | tag | kind | arity | declared in | meaning |  → 7 cells with the outer empties
        if cells.len() < 6 || !cells[1].starts_with("`0x") {
            continue;
        }
        let parse = |c: &str| u8::from_str_radix(c.trim_matches('`').trim_start_matches("0x"), 16).unwrap();
        if let Some((lo, hi)) = cells[1].split_once('–') {
            // A range row: only the reserved block belongs to the message table.
            if cells[4].contains("reserved") {
                reserved.extend(parse(lo)..=parse(hi));
            }
            continue;
        }
        let tag = parse(cells[1]);
        if !RANGES.iter().any(|r| r.contains(&tag)) {
            continue; // the item/domain table, not the message table
        }
        if cells[4].contains("FREE") {
            free.push(tag);
            continue;
        }
        let name = cells[2].trim_matches('`').to_string();
        let arity: usize = cells[3].parse().unwrap_or_else(|_| panic!("bad arity cell {:?}", cells[3]));
        reg.insert(tag, (name, arity));
    }
    (reg, free, reserved)
}

#[test]
fn the_doc_table_equals_the_code_registry() {
    let from_enum = from_enum();
    let typed = typed();
    let (doc, free, reserved) = documented();

    assert_eq!(typed, from_enum, "the Message impls and the Tag enum disagree");
    assert_eq!(from_enum, doc, "\nTag enum:\n{from_enum:#?}\ndocs/hash-function.md §5:\n{doc:#?}");

    let unused: Vec<u8> = RANGES.iter().flat_map(|r| r.clone()).filter(|t| !from_enum.contains_key(t)).collect();
    let documented_spare: Vec<u8> = free.iter().chain(&reserved).copied().collect::<std::collections::BTreeSet<u8>>().into_iter().collect();
    assert_eq!(unused, documented_spare, "tags the code leaves unused must be the rows the document marks FREE or reserved");
}

/// `Tag::ALL` is exhaustive: `from_u8` accepts exactly its bytes, and the
/// round trip through the byte is the identity.
#[test]
fn from_u8_accepts_exactly_the_registered_bytes() {
    for b in 0..=u8::MAX {
        let registered = Tag::ALL.iter().any(|&t| t as u8 == b);
        assert_eq!(Tag::from_u8(b).is_some(), registered, "byte {b:#04x}");
        if let Some(t) = Tag::from_u8(b) {
            assert_eq!(t as u8, b);
        }
    }
}

/// The protocol ranges are `0x04..=0x0F | 0x30..=0x3F` and nothing else;
/// every registered tag lies inside them, and the fresh-sponge domains
/// (`0x10..=0x2F`) and the generic items (`0x01..=0x03`) outside.
#[test]
fn is_protocol_tag_is_exactly_the_documented_ranges() {
    for b in 0..=u8::MAX {
        let inside = RANGES.iter().any(|r| r.contains(&b));
        assert_eq!(Tag::is_protocol_tag(b), inside, "byte {b:#04x}");
    }
    for &t in Tag::ALL {
        assert!(Tag::is_protocol_tag(t as u8), "{} outside the protocol ranges", t.name());
    }
    for d in [morps_hash::domain::MERKLE_LEAF, morps_hash::domain::MERKLE_NODE, morps_hash::domain::MERKLE_CAP] {
        assert!(!Tag::is_protocol_tag(d), "fresh-sponge domain {d:#04x} inside the protocol ranges");
    }
}
