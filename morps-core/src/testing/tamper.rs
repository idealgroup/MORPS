//! **The soundness tamper harness** (feature `testing`, and this crate's own
//! tests): two sweeps over a proof, each returning a [`Coverage`] table of
//! what it tried and what was refused (`CONTRIBUTING.md`, "Negative tests").
//!
//! - [`sweep`], the **wire sweep**: every cell of a [`Cells`] map (from a
//!   [`Locator`] or a prover's [`Record`]) flipped, the bytes cut and
//!   extended; each must be refused, except a cell marked unread
//!   ([`Cells::push_unread`]), which must stay accepted.
//! - [`lie_sweep`], the **dishonest prover**: message `k` moved as sent
//!   ([`lie`]) inside a [`dishonest`](crate::honesty::dishonest) scope; the verifier
//!   must refuse, and the next challenge must move (absorb binding).
//!
//! Both group by `(segment, kind)` and try every group ([`Plan`]);
//! [`Coverage::assert_sound`] fails on an accepted mutation, a panic, an
//! unbound message or an untried group. A lie the prover itself refuses to
//! continue past is `refused`, and a group of only those is untested.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};

use crate::F128;
use crate::channel::Tag;
use crate::testing::SplitMix;
use crate::trace::Event;
use crate::wire::Locator;
use morps_field::ELEM_BYTES;

// ------------------------------------------------------------ the recorder

/// One message a prover sent, as the recorder saw it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sent {
    /// Its framing tag.
    pub tag: u8,
    /// Its elements.
    pub arity: u8,
    /// The last probe mark before it (`""` before any).
    pub segment: &'static str,
    /// Prover squeezes before it: the index in [`Record::squeezes`] of the
    /// first challenge drawn after it.
    pub squeezed: usize,
}

/// What a recorded prover run sent and squeezed, in order.
#[derive(Clone, Debug, Default)]
pub struct Record {
    /// Every message, in send order.
    pub sent: Vec<Sent>,
    /// Every challenge the prover's handle squeezed, in order.
    pub squeezes: Vec<F128>,
}

impl Record {
    /// The first challenge squeezed after message `k`, if any was.
    pub fn after(&self, k: usize) -> Option<F128> {
        self.squeezes.get(self.sent[k].squeezed).copied()
    }

    /// The elements sent: the stream's length over sixteen when one handle
    /// sent everything.
    pub fn elements(&self) -> usize {
        self.sent.iter().map(|s| s.arity as usize).sum()
    }

    /// The sends as a [`Locator`]: one read a message, in send order, its
    /// segments cut where the prover's mark changed (its schedule, when one
    /// handle sent the whole stream).
    pub fn locator(&self) -> Locator {
        let events: Vec<Event> = self.sent.iter().map(|s| Event::ReadMsg { tag: s.tag, arity: s.arity }).collect();
        let mut marks = Vec::new();
        for (i, s) in self.sent.iter().enumerate() {
            if i == 0 || self.sent[i - 1].segment != s.segment {
                marks.push((s.segment, i));
            }
        }
        Locator::new(&events, &marks)
    }
}

/// The lie a run tells: element `element` of message `k` moved by `delta`.
#[derive(Clone, Copy, Debug)]
struct Lie {
    k: usize,
    element: usize,
    delta: F128,
}

#[derive(Default)]
struct Recorder {
    record: Record,
    segment: &'static str,
    lies: Vec<Lie>,
}

thread_local! {
    static RECORDER: RefCell<Option<Recorder>> = const { RefCell::new(None) };
}

/// A message on its way out, after the strategy's transform and before it
/// is absorbed and logged: recorded, and moved if it is the lie's.
pub(crate) fn on_send(tag: u8, vals: &mut [F128]) {
    RECORDER.with_borrow_mut(|r| {
        let Some(r) = r else { return };
        let k = r.record.sent.len();
        r.record.sent.push(Sent { tag, arity: vals.len() as u8, segment: r.segment, squeezed: r.record.squeezes.len() });
        for l in r.lies.iter().filter(|l| l.k == k) {
            vals[l.element % vals.len()] += l.delta;
        }
    })
}

/// A challenge the prover's handle squeezed.
pub(crate) fn on_squeeze(c: F128) {
    RECORDER.with_borrow_mut(|r| {
        if let Some(r) = r {
            r.record.squeezes.push(c);
        }
    })
}

/// A probe mark: the segment the next messages fall in.
pub(crate) fn on_mark(label: &'static str) {
    RECORDER.with_borrow_mut(|r| {
        if let Some(r) = r {
            r.segment = label;
        }
    })
}

/// Clears the recorder however the run ends.
struct Armed;

impl Armed {
    fn arm(lies: Vec<Lie>) -> Self {
        RECORDER.with_borrow_mut(|r| {
            assert!(r.is_none(), "tamper: a recording inside a recording");
            *r = Some(Recorder { lies, ..Recorder::default() });
        });
        Armed
    }
    fn take(self) -> Record {
        RECORDER.with_borrow_mut(|r| r.take().expect("armed").record)
    }
}

impl Drop for Armed {
    fn drop(&mut self) {
        RECORDER.with_borrow_mut(|r| *r = None);
    }
}

/// **Run `prove`, recording** what every prover handle on this thread
/// sends and squeezes.
pub fn record<T>(prove: impl FnOnce() -> T) -> (T, Record) {
    let armed = Armed::arm(Vec::new());
    let out = prove();
    (out, armed.take())
}

/// **Run `prove` as a dishonest prover**: element `element` (mod the
/// message's arity) of the `k`-th message sent moved by `delta` on the
/// wire and in the sponge, everything else computed as the honest prover
/// computes it. The handle hands the prover back the value it computed,
/// not the one sent. It runs in a [`dishonest`](crate::honesty::dishonest) scope:
/// past the lie the prover's honesty checks stand down.
pub fn lie<T>(k: usize, element: usize, delta: F128, prove: impl FnOnce() -> T) -> (T, Record) {
    lies(&[(k, element, delta)], prove)
}

/// **Run `prove` telling several lies at once**, each `(k, element, delta)`
/// as in [`lie`]: for the adaptive attack the single-lie sweeps cannot
/// express, a shift of many elements chosen together.
pub fn lies<T>(moved: &[(usize, usize, F128)], prove: impl FnOnce() -> T) -> (T, Record) {
    let armed = Armed::arm(moved.iter().map(|&(k, element, delta)| Lie { k, element, delta }).collect());
    let out = crate::honesty::dishonest(prove);
    (out, armed.take())
}

// ------------------------------------------------------------ the map

/// One addressed run of a proof's bytes: an element of the stream, or a
/// piece of a trailer (a salt, a symbol, a digest).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cell {
    /// Where in the protocol: a probe segment, or a trailer's section.
    pub segment: Cow<'static, str>,
    /// What it is: a message kind's name, or a trailer item's.
    pub kind: Cow<'static, str>,
    /// Its first byte.
    pub at: usize,
    /// Its bytes.
    pub len: usize,
    /// What a mutation of it must do to the verdict.
    pub expect: Expect,
}

/// What a mutation of a [`Cell`] must do to the verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Expect {
    /// Refuse it: a cell the verdict reads.
    Refused,
    /// Leave it accepted: a cell the verdict does not read (a file's
    /// unauthenticated part, `docs/proof-format.md` §3.8).
    Unchanged,
}

/// **A map of a proof's bytes**, cell by cell: what [`sweep`] mutates.
#[derive(Clone, Debug, Default)]
pub struct Cells {
    cells: Vec<Cell>,
    /// The stream's byte range, where cutting and extending it means more
    /// than cutting and extending the whole.
    stream: Option<(usize, usize)>,
}

/// A tag's name in the registry, or its byte.
pub fn tag_name(tag: u8) -> Cow<'static, str> {
    Tag::from_u8(tag).map_or_else(|| Cow::Owned(format!("{tag:#04x}")), |t| Cow::Borrowed(t.name()))
}

impl Cells {
    /// No cells.
    pub fn new() -> Self {
        Self::default()
    }

    /// Every element of `loc`'s stream, the stream starting at byte `base`:
    /// each read's elements, under the segment the read falls in
    /// ([`Locator::segment`], `""` before the first mark) and its kind.
    pub fn stream(loc: &Locator, base: usize) -> Self {
        let mut cells = Vec::new();
        for (i, r) in loc.reads().iter().enumerate() {
            let segment = loc.segment(i).unwrap_or("");
            for e in 0..r.arity as usize {
                cells.push(Cell {
                    segment: Cow::Borrowed(segment),
                    kind: tag_name(r.tag),
                    at: base + r.at + ELEM_BYTES * e,
                    len: ELEM_BYTES,
                    expect: Expect::Refused,
                });
            }
        }
        Self { cells, stream: Some((base, base + loc.len())) }
    }

    /// Every element `record`'s prover sent, as one stream from byte `base`:
    /// the map of a proof that is one handle's log, segmented by the
    /// prover's marks.
    pub fn sent(record: &Record, base: usize) -> Self {
        let mut cells = Vec::new();
        let mut at = base;
        for s in &record.sent {
            for _ in 0..s.arity {
                cells.push(Cell { segment: Cow::Borrowed(s.segment), kind: tag_name(s.tag), at, len: ELEM_BYTES, expect: Expect::Refused });
                at += ELEM_BYTES;
            }
        }
        Self { cells, stream: Some((base, at)) }
    }

    /// Add a cell: `len` bytes at `at`, a `kind` of `segment`.
    pub fn push(&mut self, segment: impl Into<Cow<'static, str>>, kind: impl Into<Cow<'static, str>>, at: usize, len: usize) -> &mut Self {
        self.cells.push(Cell { segment: segment.into(), kind: kind.into(), at, len, expect: Expect::Refused });
        self
    }

    /// Add a cell the verdict does not read: a mutation of it must leave the
    /// proof accepted ([`Expect::Unchanged`]).
    pub fn push_unread(&mut self, segment: impl Into<Cow<'static, str>>, kind: impl Into<Cow<'static, str>>, at: usize, len: usize) -> &mut Self {
        self.cells.push(Cell { segment: segment.into(), kind: kind.into(), at, len, expect: Expect::Unchanged });
        self
    }

    /// Append `other`'s cells; its stream becomes this map's if this one
    /// has none.
    pub fn extend(&mut self, other: Cells) {
        self.cells.extend(other.cells);
        self.stream = self.stream.or(other.stream);
    }

    /// The cells, in order.
    pub fn cells(&self) -> &[Cell] {
        &self.cells
    }

    /// The stream's byte range, if the map has one.
    pub fn stream_range(&self) -> Option<(usize, usize)> {
        self.stream
    }
}

// ------------------------------------------------------------ the plan

/// How much of each `(segment, kind)` group a sweep tries.
#[derive(Clone, Copy, Debug)]
pub enum Plan {
    /// Every cell, every message.
    Full,
    /// Each group's first and last, and `random` more drawn by `seed`.
    Sample {
        /// Draws past the first and last, per group.
        random: usize,
        /// The draws' seed.
        seed: u64,
    },
}

impl Plan {
    /// The members of a group of `n` to try, ascending.
    fn pick(&self, n: usize, rng: &mut SplitMix) -> Vec<usize> {
        match *self {
            Plan::Full => (0..n).collect(),
            Plan::Sample { random, .. } => {
                let mut v = vec![0, n - 1];
                v.extend((0..random).map(|_| (rng.word() % n as u64) as usize));
                v.sort_unstable();
                v.dedup();
                v
            }
        }
    }

    fn seed(&self) -> u64 {
        match *self {
            Plan::Full => 0x7A3F_E5ED,
            Plan::Sample { seed, .. } => seed,
        }
    }
}

// ------------------------------------------------------------ the table

/// One `(segment, kind)` row of a [`Coverage`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Group {
    /// Cells (messages) the proof holds.
    pub present: usize,
    /// Mutations (lies) tried.
    pub tried: usize,
    /// Refused by the verifier.
    pub caught: usize,
    /// Lies the prover refused to continue past (no proof to judge).
    pub refused: usize,
    /// Lies accepted where the kind is free ([`lie_sweep`]'s `free`).
    pub free: usize,
    /// Lies with no prover squeeze after them, whose binding is unchecked.
    pub unbindable: usize,
    /// Mutations of a cell the verdict does not read, accepted as they
    /// must be ([`Expect::Unchanged`]).
    pub ignored: usize,
}

/// What went wrong at one mutation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// The verifier accepted it.
    Accepted,
    /// The verifier panicked, with this message.
    Panicked(String),
    /// The challenge after the lied-about message did not move.
    Unbound,
    /// The verifier refused a mutation of a cell it does not read
    /// ([`Expect::Unchanged`]).
    Read,
}

/// One finding: where, what was done, and the verdict.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Finding {
    /// The group's segment.
    pub segment: String,
    /// The group's kind.
    pub kind: String,
    /// The mutation, spelled so it can be reproduced.
    pub what: String,
    /// What happened.
    pub verdict: Verdict,
}

/// **A sweep's table**: per `(segment, kind)`, what the proof holds, what
/// was tried and what was refused; and every finding.
#[derive(Clone, Debug, Default)]
pub struct Coverage {
    /// What was swept.
    pub title: String,
    /// The rows, by `(segment, kind)`.
    pub groups: BTreeMap<(String, String), Group>,
    /// Every accepted mutation, panic and unbound message.
    pub findings: Vec<Finding>,
}

impl Coverage {
    fn new(title: &str) -> Self {
        Self { title: title.into(), ..Self::default() }
    }

    fn group(&mut self, segment: &str, kind: &str) -> &mut Group {
        self.groups.entry((segment.into(), kind.into())).or_default()
    }

    fn find(&mut self, segment: &str, kind: &str, what: String, verdict: Verdict) {
        self.findings.push(Finding { segment: segment.into(), kind: kind.into(), what, verdict });
    }

    /// The groups present but never put to the verifier: nothing tried, or
    /// every lie refused by the prover.
    pub fn untested(&self) -> Vec<&(String, String)> {
        self.groups.iter().filter(|(_, g)| g.present > 0 && g.tried == g.refused).map(|(k, _)| k).collect()
    }

    /// Mutations tried, across groups.
    pub fn tried(&self) -> usize {
        self.groups.values().map(|g| g.tried).sum()
    }

    /// **Fail unless the sweep was clean**: no finding, and every group
    /// present tried. The table is printed either way (a test's captured
    /// output, shown under `--nocapture`).
    ///
    /// # Panics
    ///
    /// Listing the findings and the untested groups, under the table.
    pub fn assert_sound(&self) {
        println!("{self}");
        let untested = self.untested();
        if self.findings.is_empty() && untested.is_empty() {
            return;
        }
        let mut msg = format!("{self}");
        for f in &self.findings {
            msg += &format!("\n  {:?} at {} / {}: {}", f.verdict, f.segment, f.kind, f.what);
        }
        for (s, k) in untested {
            msg += &format!("\n  untested: {s} / {k}");
        }
        panic!("{msg}");
    }
}

impl fmt::Display for Coverage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "{}: {} tried, {} findings", self.title, self.tried(), self.findings.len())?;
        writeln!(
            f,
            "  {:<28} {:<24} {:>7} {:>6} {:>6} {:>7} {:>5} {:>6} {:>7}",
            "segment", "kind", "present", "tried", "caught", "refused", "free", "unbind", "ignored"
        )?;
        for ((s, k), g) in &self.groups {
            writeln!(
                f,
                "  {:<28} {:<24} {:>7} {:>6} {:>6} {:>7} {:>5} {:>6} {:>7}",
                if s.is_empty() { "-" } else { s },
                k,
                g.present,
                g.tried,
                g.caught,
                g.refused,
                g.free,
                g.unbindable,
                g.ignored
            )?;
        }
        Ok(())
    }
}

/// A caught panic's message.
fn panic_message(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_else(|| "a panic".into())
}

// ------------------------------------------------------------ the sweeps

/// **The wire sweep**: `bytes` (which `verify` accepts) mutated cell by
/// cell under `plan`, one bit of each tried cell flipped (the bit drawn by
/// the plan's seed, so an element moves by a nonzero `2^b`), then cut by
/// one byte and by one element (and, sampled, at `random` seeded lengths),
/// and extended by one zero element; when the map has a stream inside a
/// larger file, its last element is also dropped and a zero element
/// inserted after it. Each must be refused by `verify`
/// with an `Err`; an `Ok` or a panic is a finding. The length rows are
/// segment `"length"`.
///
/// # Panics
///
/// If `verify` refuses the honest `bytes`, or a cell lies outside them.
pub fn sweep<E: fmt::Debug>(title: &str, bytes: &[u8], cells: &Cells, plan: Plan, verify: impl Fn(&[u8]) -> Result<(), E>) -> Coverage {
    if let Err(e) = verify(bytes) {
        panic!("{title}: the honest proof is refused: {e:?}");
    }
    let mut cov = Coverage::new(title);
    let judge = |b: &[u8]| catch_unwind(AssertUnwindSafe(|| verify(b).is_err()));
    let mut by_group: BTreeMap<(&str, &str), Vec<&Cell>> = BTreeMap::new();
    for c in &cells.cells {
        assert!(c.at + c.len <= bytes.len() && c.len > 0, "{title}: a cell outside the proof: {c:?}");
        by_group.entry((&c.segment, &c.kind)).or_default().push(c);
    }
    let mut rng = SplitMix(plan.seed());
    for ((segment, kind), members) in by_group {
        cov.group(segment, kind).present = members.len();
        for i in plan.pick(members.len(), &mut rng) {
            let c = members[i];
            let bit = (rng.word() % (8 * c.len) as u64) as usize;
            let mut bad = bytes.to_vec();
            bad[c.at + bit / 8] ^= 1 << (bit % 8);
            let what = || format!("cell {i} of {} (byte {} bit {})", members.len(), c.at + bit / 8, bit % 8);
            cov.group(segment, kind).tried += 1;
            match (judge(&bad), c.expect) {
                (Ok(true), Expect::Refused) => cov.group(segment, kind).caught += 1,
                (Ok(false), Expect::Unchanged) => cov.group(segment, kind).ignored += 1,
                (Ok(false), Expect::Refused) => cov.find(segment, kind, what(), Verdict::Accepted),
                (Ok(true), Expect::Unchanged) => cov.find(segment, kind, what(), Verdict::Read),
                (Err(p), _) => cov.find(segment, kind, what(), Verdict::Panicked(panic_message(&*p))),
            }
        }
    }
    let mut lengths: Vec<(&str, Vec<u8>)> = vec![("cut 1 byte", bytes[..bytes.len().saturating_sub(1)].to_vec())];
    if bytes.len() >= ELEM_BYTES {
        lengths.push(("cut 1 element", bytes[..bytes.len() - ELEM_BYTES].to_vec()));
    }
    lengths.push(("extend 1 element", [bytes, &[0u8; ELEM_BYTES][..]].concat()));
    if let Plan::Sample { random, .. } = plan {
        for _ in 0..random {
            let cut = (rng.word() % bytes.len() as u64) as usize;
            lengths.push(("cut at random", bytes[..cut].to_vec()));
        }
    }
    if let Some((_, to)) = cells.stream.filter(|&(from, to)| (from, to) != (0, bytes.len()) && to > from) {
        lengths.push(("stream cut 1 element", [&bytes[..to - ELEM_BYTES], &bytes[to..]].concat()));
        lengths.push(("stream extend 1 element", [&bytes[..to], &[0u8; ELEM_BYTES][..], &bytes[to..]].concat()));
    }
    for (kind, bad) in lengths {
        let g = cov.group("length", kind);
        g.present += 1;
        g.tried += 1;
        match judge(&bad) {
            Ok(true) => cov.group("length", kind).caught += 1,
            Ok(false) => cov.find("length", kind, format!("{} bytes", bad.len()), Verdict::Accepted),
            Err(p) => cov.find("length", kind, format!("{} bytes", bad.len()), Verdict::Panicked(panic_message(&*p))),
        }
    }
    cov
}

/// **The dishonest-prover sweep**: `prove` run honestly (recorded) and
/// verified, then once a lie under `plan` ([`lie`]: a seeded nonzero `δ` on
/// a seeded element of message `k`), grouped by the prover's
/// `(segment, kind)`. Each lie's proof must be refused by `verify` — unless
/// its kind is one of `free`, a message the protocol leaves to the prover
/// (a grind's nonce at a low grind), whose lie may be accepted — and the
/// first challenge the prover squeezes after message `k` must differ from
/// the honest run's (unless none is squeezed after it). A prover that
/// panics past its lie is asked again with `δ = 1` (a nonce is a widened
/// `u64`), and counted `refused` if it panics again.
///
/// # Panics
///
/// If `verify` refuses the honest proof, if the prover sends nothing on
/// this thread, or if a lying run sends a different number of messages.
pub fn lie_sweep<P, E: fmt::Debug>(title: &str, plan: Plan, free: &[u8], prove: impl Fn() -> P, verify: impl Fn(&P) -> Result<(), E>) -> Coverage {
    let (honest, rec) = record(&prove);
    assert!(!rec.sent.is_empty(), "{title}: the prover sent nothing on this thread");
    if let Err(e) = verify(&honest) {
        panic!("{title}: the honest proof is refused: {e:?}");
    }
    drop(honest);
    let mut cov = Coverage::new(title);
    let mut by_group: BTreeMap<(&str, Cow<'static, str>), Vec<usize>> = BTreeMap::new();
    for (k, s) in rec.sent.iter().enumerate() {
        by_group.entry((s.segment, tag_name(s.tag))).or_default().push(k);
    }
    let mut rng = SplitMix(plan.seed());
    for ((segment, kind), members) in &by_group {
        cov.group(segment, kind).present = members.len();
        for i in plan.pick(members.len(), &mut rng) {
            let k = members[i];
            let s = rec.sent[k];
            let element = (rng.word() % s.arity as u64) as usize;
            let delta = loop {
                let d = rng.f128();
                if d != F128::ZERO {
                    break d;
                }
            };
            cov.group(segment, kind).tried += 1;
            // A prover that refuses a wide δ (a nonce's high half, which its
            // own decoding rejects) is asked again with δ = 1.
            let run = |delta: F128| catch_unwind(AssertUnwindSafe(|| lie(k, element, delta, &prove))).ok().map(|r| (r, delta));
            let Some(((proof, lied), delta)) = run(delta).or_else(|| run(F128::ONE)) else {
                cov.group(segment, kind).refused += 1;
                continue;
            };
            let what = || format!("message {k} ({} of {}), element {element}, δ = {:#x}", i, members.len(), delta.to_u128());
            assert_eq!(lied.sent.len(), rec.sent.len(), "{title}: a lie at message {k} changed the message count");
            match (rec.after(k), lied.after(k)) {
                (Some(a), Some(b)) if a == b => cov.find(segment, kind, what(), Verdict::Unbound),
                (None, _) | (_, None) => cov.group(segment, kind).unbindable += 1,
                _ => {}
            }
            match catch_unwind(AssertUnwindSafe(|| verify(&proof).is_err())) {
                Ok(true) => cov.group(segment, kind).caught += 1,
                Ok(false) if free.contains(&s.tag) => cov.group(segment, kind).free += 1,
                Ok(false) => cov.find(segment, kind, what(), Verdict::Accepted),
                Err(p) => cov.find(segment, kind, what(), Verdict::Panicked(panic_message(&*p))),
            }
        }
    }
    cov
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::channel::{Count, MAX_ARITY, Message, Prover, Shape, Sink, Verifier};
    use crate::sym::{Native, Plain, Source};
    use crate::wire::ProofReader;

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    struct Pair([F128; 2]);
    impl Message for Pair {
        const TAG: u8 = Tag::RoundPair as u8;
        const ARITY: usize = 2;
        fn encode(&self, out: &mut [F128; MAX_ARITY]) {
            out[..2].copy_from_slice(&self.0);
        }
        fn decode(src: &[F128]) -> Self {
            Self([src[0], src[1]])
        }
    }

    const TOY: Shape = Shape::new(&[(Tag::RoundPair, Count::Var)]);

    /// A toy protocol: `n` pairs, each `(c, c + challenge)` for the
    /// previous challenge `c`; the verifier checks the chain, and with
    /// `absorb = false` reads its last pair without checking it.
    fn prove(n: usize) -> Vec<u8> {
        let mut p = Prover::new(b"tamper-toy", Plain);
        p.run_phase(TOY, n, |k| {
            let mut c = F128::ONE;
            for _ in 0..n {
                let r = k.challenge();
                k.message(Pair([c, c + r]));
                c = k.challenge();
            }
        });
        p.log().to_vec()
    }

    fn verify(bytes: &[u8], n: usize, check_last: bool) -> Result<(), crate::VerifyError> {
        let mut v = Verifier::new(b"tamper-toy", Native, ProofReader::new(bytes));
        v.run_phase(TOY, n, |src| {
            let mut c = F128::ONE;
            for i in 0..n {
                let r = *src.challenge();
                let m = src.message::<Pair>()?.map(crate::sym::Fixed::into_inner);
                if (i + 1 < n || check_last) && (m[0] != c || m[1] != c + r) {
                    return Err(crate::VerifyError::Setup("chain".into()));
                }
                c = *src.challenge();
            }
            Ok(())
        })?;
        v.finish()
    }

    /// The recorder sees every message and squeeze of the handle, in
    /// order, and the map of its log is the log.
    #[test]
    fn the_recorder_maps_the_log() {
        let (log, rec) = record(|| prove(3));
        assert_eq!(rec.sent.len(), 3);
        assert_eq!(rec.squeezes.len(), 6);
        assert_eq!(rec.sent[1].squeezed, 3, "the challenge before it and both around the first");
        assert_eq!(16 * rec.elements(), log.len());
        let cells = Cells::sent(&rec, 0);
        assert_eq!(cells.cells().len(), 6);
        assert_eq!(cells.stream_range(), Some((0, log.len())));
        assert_eq!(Cells::stream(&rec.locator(), 0).cells(), cells.cells(), "the record's locator maps it alike");
    }

    /// A sound verifier sweeps clean; one that skips its last check is
    /// caught at exactly that message's elements.
    #[test]
    fn the_wire_sweep_finds_an_unchecked_element() {
        let (log, rec) = record(|| prove(4));
        let cells = Cells::sent(&rec, 0);
        let cov = sweep("toy", &log, &cells, Plan::Full, |b| verify(b, 4, true));
        cov.assert_sound();
        assert_eq!(cov.tried(), 8 + 3);
        let cov = sweep("toy, last unchecked", &log, &cells, Plan::Full, |b| verify(b, 4, false));
        assert_eq!(cov.findings.len(), 2, "{cov}");
        assert!(cov.findings.iter().all(|f| f.verdict == Verdict::Accepted));
    }

    /// The dishonest prover: a lie is caught where it is checked, its
    /// challenge moves, and the last message's lie is accepted by the
    /// verifier that skips it.
    #[test]
    fn the_lie_sweep_binds_and_catches() {
        let cov = lie_sweep("toy", Plan::Full, &[], || prove(4), |b| verify(b, 4, true));
        cov.assert_sound();
        assert_eq!(cov.tried(), 4);
        let cov = lie_sweep("toy, last unchecked", Plan::Full, &[], || prove(4), |b| verify(b, 4, false));
        assert_eq!(cov.findings.len(), 1);
        assert_eq!(cov.findings[0].verdict, Verdict::Accepted);
        let cov = lie_sweep("toy, last free", Plan::Full, &[Pair::TAG], || prove(4), |b| verify(b, 4, false));
        cov.assert_sound();
    }

    /// A sampled plan tries every group's first and last at least.
    #[test]
    fn a_sample_tries_every_group() {
        let (log, rec) = record(|| prove(9));
        let mut cells = Cells::sent(&rec, 0);
        cells.push("trailer", "byte", log.len() - 1, 1);
        let cov = sweep("toy", &log, &cells, Plan::Sample { random: 1, seed: 7 }, |b| verify(b, 9, true));
        let g = cov.groups[&(String::new(), "RoundPair".to_string())];
        assert!((2..=3).contains(&g.tried) && g.present == 18, "{cov}");
        assert_eq!(cov.groups[&("trailer".to_string(), "byte".to_string())].tried, 1);
        assert!(cov.untested().is_empty());
    }

    /// A verifier that panics on a mutation is a finding, not a pass.
    #[test]
    fn a_panic_is_a_finding() {
        let (log, rec) = record(|| prove(2));
        let cells = Cells::sent(&rec, 0);
        let cov = sweep("toy", &log, &cells, Plan::Full, |b| {
            if b.len() != log.len() {
                panic!("a short proof");
            }
            verify(b, 2, true)
        });
        assert!(cov.findings.iter().any(|f| matches!(f.verdict, Verdict::Panicked(_))));
    }
}
