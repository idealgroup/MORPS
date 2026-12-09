//! **A proof file's map, for the tamper harness**
//! ([`morps_core::testing::tamper`]): every section of a `MORPSP01` file
//! (`morps_artifact::file`) as cells — the header's fields, the stream's elements by
//! segment and kind, the column count, each opened column's salt and
//! symbols, the siblings, the deferred outputs — so a wire sweep of a level
//! reaches the bytes a verifier never absorbs as well as the ones it does.

use morps_core::testing::tamper::Cells;
use morps_core::wire::Locator;

use crate::mode::Mode;
use crate::zk::Pcs;
use morps_artifact::file::{FileDims, FileShape, Header, ProofFile};
use morps_core::cs::Pcs as _;

/// **Who judges a swept file**, which says what its deferred outputs'
/// mutations must do (`docs/proof-format.md` §3.8): a verifier or a
/// decider does not read them, so the proof stays accepted; a parent's
/// prover reads them, so the verdict through it refuses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Judge {
    /// A verifier or a decider of the file.
    Verifier,
    /// A parent's prover over the file as its child, then a decider.
    Parent,
}

/// **The map of a file [`ProofFile::write`] wrote** under `shape` and
/// `header` with `n` opened columns and `d` deferred outputs: the
/// header byte by byte (segment `"header"`), the stream as `stream` maps it
/// from the stream's offset, the count, the columns and the siblings
/// (segment `"trailer"`), then the deferred outputs' count and each output
/// (segment `"deferred"`), the outputs cells `judge` does not read when it
/// is a verifier. A symbol is sixteen bytes.
pub fn file_cells(shape: &FileShape, header: &Header, (n, d): (usize, usize), judge: Judge, stream: impl Fn(usize) -> Cells) -> Cells {
    let (mut c, mut at) = (Cells::new(), 0);
    for (seg, kind, len) in shape.sections(header, n, d) {
        match (seg, kind) {
            ("stream", _) => c.extend(stream(at)),
            _ if len == 0 => {}
            ("header", _) => (0..len).for_each(|i| _ = c.push(seg, kind, at + i, 1)),
            ("deferred", "output") if judge == Judge::Verifier => _ = c.push_unread(seg, kind, at, len),
            _ => _ = c.push(seg, kind, at, len),
        }
        at += len;
    }
    c
}

/// **A level's proof as a file, and its map**, without an artifact: the
/// opening record read off `pcs` (a hand-built PCS's level has no tape to
/// read it off), the schedule of `loc`'s reads, and `artifact` standing
/// in for `H(A)`; the header names it, `public` and `label`. What a level
/// test sweeps where a decider is not in play: its verify closure parses
/// the bytes under the returned shape ([`ProofFile::parse`]) and keys its
/// verifier from the parsed header.
///
/// # Panics
///
/// If the file does not write.
pub fn proof_file<H: Mode>(pcs: &Pcs<H>, loc: &Locator, artifact: [u8; 32], public: &[u8], label: &[u8], file: &ProofFile) -> (FileShape, Vec<u8>, Cells) {
    let schedule = loc.reads().iter().map(|r| (r.tag, r.arity)).collect();
    let dims = pcs.opening_dims();
    let shape = FileShape::new(
        artifact,
        schedule,
        pcs.commitment_len(),
        pcs.layout().salt_bytes,
        FileDims { n_rows: pcs.layout().n_rows, log_domain: dims.log_domain, n_queries: dims.n_queries },
    );
    let header = Header { artifact, public: public.to_vec(), label: label.to_vec() };
    let bytes = file.write(&header, &shape).expect("the file writes");
    let n = (file.opened.columns().len(), file.deferred.len());
    let cells = file_cells(&shape, &header, n, Judge::Verifier, |base| Cells::stream(loc, base));
    (shape, bytes, cells)
}

/// **A wire sweep of a proof file's bytes** ([`morps_core::testing::tamper::sweep`]):
/// the map [`file_cells`] draws of `bytes`, read under `shape`, its stream's
/// reads placed by `loc` (a recording's, with its phase marks, or
/// `Locator::new` over the artifact's schedule, kinds alone). `verify` takes
/// the bytes whole: a decider's `decide`, or a parse and a verifier, or a
/// parent's prover and a decider, as `judge` says.
///
/// # Panics
///
/// If `bytes` does not parse under `shape`, or `loc` is not its stream's
/// schedule.
pub fn file_sweep<E: std::fmt::Debug>(
    title: &str,
    bytes: &[u8],
    shape: &FileShape,
    loc: &Locator,
    plan: morps_core::testing::tamper::Plan,
    judge: Judge,
    verify: impl Fn(&[u8]) -> Result<(), E>,
) -> morps_core::testing::tamper::Coverage {
    let (header, file) = ProofFile::parse(bytes, shape).expect("the file parses");
    assert_eq!(loc.len(), file.stream.len(), "the locator is the file's schedule");
    let cells = file_cells(shape, &header, (file.opened.columns().len(), file.deferred.len()), judge, |base| Cells::stream(loc, base));
    morps_core::testing::tamper::sweep(title, bytes, &cells, plan, verify)
}

/// The [`Locator`] of a shape's schedule, no segments: what a sweep with
/// no recording's marks places the stream by.
pub fn schedule_locator(shape: &FileShape) -> Locator {
    let events: Vec<morps_core::trace::Event> = shape.schedule.iter().map(|&(tag, arity)| morps_core::trace::Event::ReadMsg { tag, arity }).collect();
    Locator::new(&events, &[])
}
