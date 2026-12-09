//! **The proof format's census** (`docs/proof-format.md` §6, §10): a
//! level proof's stream, walked from its verifier's whole schedule — the
//! level's tape, which runs through the opening's row half, then the
//! opening's query half — against the
//! proof file's own stream, in order.
//!
//! The walk is the format's premise checked: every message the schedule
//! reads is there, and the stream holds nothing the schedule does not
//! read. Its bytes are the prover's byte log
//! (`morps_core::channel::Prover::log`, §5.4).

use std::collections::BTreeMap;

use morps_artifact::file::{Header, ProofFile};
use morps_core::channel::Tag;
use morps_core::trace::Event;
use morps_core::wire::ProofReader;
use morps_pcs::ZkPcs;

pub mod morpsa13;
pub mod tamper;

/// A proof's schedule, walked against its stream.
pub struct Walked {
    /// Per tag: messages and elements.
    pub per_tag: BTreeMap<u8, (usize, usize)>,
    /// Messages read.
    pub msgs: usize,
}

/// **Walk `events` (a level's tape, which ends on the opening's query half) against
/// `stream`**, a proof file's: one message of the schedule's arity a
/// read.
///
/// # Panics
///
/// If a read is not served, or the stream is left holding bytes.
pub fn walk(events: &[Event], stream: &[u8]) -> Walked {
    let mut reader = ProofReader::new(stream);
    let mut per_tag: BTreeMap<u8, (usize, usize)> = BTreeMap::new();
    let mut msgs = 0usize;
    for (tag, arity) in events.iter().filter_map(Event::read) {
        assert!(reader.next(arity as usize).is_some(), "the schedule reads {tag:#04x} and the stream has none left");
        let t = per_tag.entry(tag).or_default();
        t.0 += 1;
        t.1 += arity as usize;
        msgs += 1;
    }
    assert_eq!(reader.remaining(), 0, "the stream holds messages the schedule never reads");
    Walked { per_tag, msgs }
}

/// **A proof's census** (`docs/proof-format.md` §6): its table, and the
/// two totals a standing test holds it to.
pub struct Census {
    /// The table: the stream by tag, the opening, the trailer, the header
    /// and the framings not taken.
    pub text: String,
    /// The file's bytes, section by section: the header, the stream, the
    /// trailer and the deferred outputs.
    pub total: usize,
    /// The deferred outputs' bytes (§3.8): framing, not proof.
    pub deferred: usize,
    /// The internal count (`FileShape::proof_bytes`).
    pub internal: usize,
}

/// The census of one proof: its message stream by tag, the trailer, and
/// the bytes each encoding option costs.
pub fn census(events: &[Event], pcs: &ZkPcs, file: &ProofFile, header: &Header) -> Census {
    let Walked { per_tag, msgs } = walk(events, &file.stream);
    let elems = file.stream.len() / 16;
    let o = &file.opened;
    let n_cols = o.columns().len();
    let sym = pcs.layout().leaf_symbol_bytes();
    let paths = o.siblings().len();
    let trailer = 4 + n_cols * (16 + sym) + 32 * paths;
    let head = header.byte_len();
    let stream = file.stream.len();
    let deferred = if file.deferred.is_empty() { 0 } else { 4 + 16 * file.deferred.len() };
    let total = head + stream + trailer + deferred;
    let internal = stream + trailer - 4 - 8;
    let mut s = String::new();
    use std::fmt::Write;
    writeln!(s, "  messages {msgs}, elements {elems}: stream {stream} B").unwrap();
    for (tag, (m, e)) in &per_tag {
        let name = Tag::from_u8(*tag).map_or("?", Tag::name);
        writeln!(s, "    {tag:#04x} {name:<12} {m:>6} msgs {e:>7} elems {:>8} B", 16 * e).unwrap();
    }
    let dims = pcs.opening_dims();
    writeln!(
        s,
        "  opening: w {}, rounds {}, K {}, log_domain {}, queries {}, grind {}",
        dims.width, dims.rounds, dims.row, dims.log_domain, dims.n_queries, dims.grind_bits
    )
    .unwrap();
    writeln!(s, "  trailer: {n_cols} columns x (16 salt + {sym} symbols) + {paths} siblings x 32 + 4 count = {trailer} B").unwrap();
    writeln!(s, "  deferred outputs: {} = {deferred} B", file.deferred.len()).unwrap();
    writeln!(s, "  header {head} B (label {} B, public {} B)", header.label.len(), header.public.len()).unwrap();
    writeln!(s, "  total {total} B; internal count (FileShape::proof_bytes) {internal} B; framing {} B", total - internal).unwrap();
    writeln!(s, "  tags written: +{msgs} B; a u32 length a message: +{} B", 4 * msgs).unwrap();
    Census { text: s, total, deferred, internal }
}
