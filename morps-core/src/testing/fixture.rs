//! **The fixture emitters' toolkit** (feature `testing`, and this crate's
//! own tests): what every fixture writer for the Python decider
//! (`examples/emit_*.rs` across the workspace) writes the same way.
//!
//! - JSON pieces: [`hex`] (a field element), [`hexes`], [`reads_json`]
//!   (bytes are `morps_field::hex::encode`).
//! - Replays: [`Logged`] reads a proof's stream and logs what it hands out
//!   (optionally one value moved, or the stream cut at a read); [`Given`]
//!   hands out exactly a list of reads.
//! - [`LoggedLeaf`], a leaf that logs each call.
//! - A case: [`run`] (the Rust interpreter's verdict on a stream, inputs
//!   taken as given), [`case_json`] and [`verdict_json`] (the case's JSON),
//!   [`case`] (both).

use std::cell::RefCell;
use std::collections::VecDeque;
use std::fmt::Write as _;
use std::rc::Rc;

use crate::F128;
use crate::artifact::TapeArtifact;
use crate::channel::Replay;
use crate::interp::{self, Instance};
use crate::sym::Leaf;
use crate::transcript::{Keyed, Transcript};
use crate::wire::ProofReader;

/// A field element as JSON: its 32 hex digits, quoted.
pub fn hex(v: F128) -> String {
    format!("\"{}\"", morps_field::hex::element(v))
}

/// Field elements as a JSON list of [`hex`].
pub fn hexes(vs: &[F128]) -> String {
    let v: Vec<String> = vs.iter().map(|&x| hex(x)).collect();
    format!("[{}]", v.join(","))
}

/// Reads as a JSON list: per read `[tag,[values]]`.
pub fn reads_json(reads: &[(u8, Vec<F128>)]) -> String {
    let v: Vec<String> = reads.iter().map(|(tag, vals)| format!("[{tag},{}]", hexes(vals))).collect();
    format!("[{}]", v.join(","))
}

/// The reads a replay hands out, in order: per read its tag and values.
pub type ReadLog = Rc<RefCell<Vec<(u8, Vec<F128>)>>>;

/// A replay over a proof's stream that logs every read it hands out.
pub struct Logged<'a> {
    reader: ProofReader<'a>,
    /// What it handed out.
    pub log: ReadLog,
    bump: Option<usize>,
    stop: Option<usize>,
}

impl<'a> Logged<'a> {
    /// The stream as it is.
    pub fn new(stream: &'a [u8]) -> Self {
        Logged { reader: ProofReader::new(stream), log: Rc::default(), bump: None, stop: None }
    }

    /// Hand out read `k`'s first value off by one (none when `None`).
    pub fn bump(self, k: Option<usize>) -> Self {
        Logged { bump: k, ..self }
    }

    /// Refuse read `k`: the stream ends there (nowhere when `None`).
    pub fn stop(self, k: Option<usize>) -> Self {
        Logged { stop: k, ..self }
    }
}

impl Replay for Logged<'_> {
    fn get(&mut self, tag: u8, out: &mut [F128]) -> bool {
        let k = self.log.borrow().len();
        if self.stop == Some(k) {
            return false;
        }
        let read = self.reader.get(tag, out);
        if read && self.bump == Some(k) {
            out[0] += F128::ONE;
        }
        if read {
            self.log.borrow_mut().push((tag, out.to_vec()));
        }
        read
    }
    fn is_eof(&self) -> bool {
        self.stop.is_none() && self.reader.is_eof()
    }
}

/// Exactly the given reads, then nothing.
pub struct Given(pub VecDeque<(u8, Vec<F128>)>);

impl Replay for Given {
    fn get(&mut self, tag: u8, out: &mut [F128]) -> bool {
        match self.0.front() {
            Some((t, v)) if *t == tag && v.len() == out.len() => {
                out.copy_from_slice(v);
                self.0.pop_front();
                true
            }
            _ => false,
        }
    }
    fn is_eof(&self) -> bool {
        self.0.is_empty()
    }
}

/// Leaf calls in call order: per call its arguments and outputs.
pub type CallLog = RefCell<Vec<(Vec<F128>, Vec<F128>)>>;

/// A leaf that logs each call's arguments and outputs.
pub struct LoggedLeaf<'a> {
    /// The leaf that answers.
    pub inner: &'a dyn Leaf,
    /// Where each call is logged.
    pub log: &'a CallLog,
}

impl<'a> LoggedLeaf<'a> {
    /// Each of `leaves`, logging into one `log`.
    pub fn each(leaves: &[&'a dyn Leaf], log: &'a CallLog) -> Vec<LoggedLeaf<'a>> {
        leaves.iter().map(|&inner| LoggedLeaf { inner, log }).collect()
    }
}

impl Leaf for LoggedLeaf<'_> {
    fn id(&self) -> &'static str {
        self.inner.id()
    }
    fn param(&self) -> Vec<F128> {
        self.inner.param()
    }
    fn matrix(&self) -> Option<[u8; 32]> {
        self.inner.matrix()
    }
    fn eval(&self, inputs: &[F128]) -> Vec<F128> {
        let out = self.inner.eval(inputs);
        self.log.borrow_mut().push((inputs.to_vec(), out.clone()));
        out
    }
}

/// What a case's run handed out and gave: its reads, its leaf calls, its
/// outputs (`None`: refused).
pub struct Ran {
    /// Each read's tag and values, in order.
    pub reads: Vec<(u8, Vec<F128>)>,
    /// Each leaf call's arguments and outputs, in order.
    pub calls: Vec<(Vec<F128>, Vec<F128>)>,
    /// The run's outputs, or `None` if it refused.
    pub outputs: Option<Vec<F128>>,
}

impl Ran {
    /// Whether the run accepted.
    pub fn accepted(&self) -> bool {
        self.outputs.is_some()
    }

    /// Every leaf call's outputs, in call order, one list.
    pub fn leaf_outputs(&self) -> Vec<F128> {
        self.calls.iter().flat_map(|(_, o)| o.iter().copied()).collect()
    }
}

/// The Rust interpreter's run of `art` over `replay`, on a sponge keyed with
/// `label` and the artifact's hash, `inputs` taken as given
/// ([`interp::assume_fixed::run`]), each leaf call logged.
pub fn run(label: &[u8], art: &TapeArtifact, leaves: &[&dyn Leaf], inputs: &[F128], replay: Logged<'_>) -> Ran {
    let calls = CallLog::default();
    let logged = LoggedLeaf::each(leaves, &calls);
    let leaves: Vec<&dyn Leaf> = logged.iter().map(|l| l as &dyn Leaf).collect();
    let mut t = Transcript::keyed(Keyed::new(label, &art.hash));
    let log = replay.log.clone();
    let outputs = interp::assume_fixed::run(&art.tape, &Instance { leaves: &leaves, inputs }, &mut t, replay).ok();
    let reads = log.borrow().clone();
    Ran { reads, calls: calls.into_inner(), outputs }
}

/// A case's verdict, closing its object: `"expect":"accept","outputs":[..]}`
/// or `"expect":"reject"}`.
pub fn verdict_json(outputs: Option<&[F128]>) -> String {
    match outputs {
        Some(o) => format!("\"expect\":\"accept\",\"outputs\":{}}}", hexes(o)),
        None => "\"expect\":\"reject\"}".into(),
    }
}

/// A case as a JSON object: `name`, `inputs`, `reads`, then `extra` (empty,
/// or `"k":v,` pairs), then the verdict ([`verdict_json`]).
pub fn case_json(s: &mut String, name: &str, inputs: &[F128], reads: &[(u8, Vec<F128>)], extra: &str, outputs: Option<&[F128]>) {
    write!(s, "{{\"name\":\"{name}\",\"inputs\":{},\"reads\":{},{extra}{}", hexes(inputs), reads_json(reads), verdict_json(outputs)).unwrap();
}

/// [`run`], written as [`case_json`] with nothing between the reads and the
/// verdict.
pub fn case(s: &mut String, name: &str, label: &[u8], art: &TapeArtifact, leaves: &[&dyn Leaf], inputs: &[F128], replay: Logged<'_>) -> Ran {
    let ran = run(label, art, leaves, inputs, replay);
    case_json(s, name, inputs, &ran.reads, "", ran.outputs.as_deref());
    ran
}
