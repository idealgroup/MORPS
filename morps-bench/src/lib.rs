//! **A bench of a MORPS family** (README.md, "Bench"): keygen, the setups,
//! `check`, `prove` and the decider's verdict of a [`Workload`], each timed
//! and its heap metered at each thread count, over the public `morps` crate.
//!
//! - **[`main`]** is a bench binary's whole `main` over its workloads: it
//!   reads the command line, keeps each workload's key directory in the
//!   system's temporary directory, and runs every cell (a thread count and a
//!   [`Stage`]) in a process of its own, so that each starts as a fresh
//!   prover or verifier does.
//! - **[`page`]** is the same bench for a browser page, which has no
//!   processes or files: the command line's cells, one cell over its
//!   directory's bytes, and the report of their outputs.
//! - **A cell** (`cell`) runs its stage once cold under the counting
//!   allocator, for its peak, then `reps` times uncounted, for its times.
//! - **The report** (`report`) is a table by thread count, the same in
//!   full (`--format detail`) or as JSON (`--format json`), and with
//!   `--phases` each run's phases by the prover's `morps_core::probe` marks.
//!
//! [`generic`] holds the workloads without an application.

#![allow(clippy::disallowed_methods, reason = "a bench crate: the truncating zip is allowed (clippy.toml)")]

mod cell;
pub mod generic;
#[cfg(not(target_arch = "wasm32"))]
mod native;
pub mod page;
mod report;

use morps::app::Step;
use morps::{Error, Family, Mode, Params, Prover, ProverSeed, RoleId, Setup};
use morps_core::testing::meter;

use cell::Cell;
#[cfg(not(target_arch = "wasm32"))]
pub use native::main;

#[global_allocator]
static ALLOC: meter::Counting = meter::Counting;

/// **A workload by name**: what a bench binary lists and a cell rebuilds.
pub struct Workload {
    /// Its name on the command line.
    pub name: &'static str,
    /// One line on what it is.
    pub about: &'static str,
    /// Its plan.
    pub plan: fn() -> Plan,
}

/// **What a workload runs**: a family and an ordered history of its steps.
pub struct Plan {
    /// The family's label.
    pub label: Vec<u8>,
    /// The network the history is proved under.
    pub params: Params,
    /// The family, declared afresh for each keygen.
    pub family: Box<dyn Fn() -> Family>,
    /// The family's roles, in its order.
    pub roles: Vec<Role>,
    /// The history: a case's children are earlier cases.
    pub cases: Vec<Case>,
}

/// A role's prover of a setup, at a network.
type MakeProver = fn(&Setup, RoleId, &Params) -> Result<Box<dyn Proves>, Error>;

/// **One role of a family** at its arity and mode.
pub struct Role {
    /// Its id in the family.
    pub id: RoleId,
    /// Its name in the report.
    pub name: &'static str,
    /// Its prover of a setup.
    make: MakeProver,
}

impl Role {
    /// The role `id` of arity `K` at mode `M`.
    pub fn new<const K: usize, M: Mode + 'static>(id: RoleId, name: &'static str) -> Self {
        Self { id, name, make: |setup, id, params| Ok(Box::new(setup.prover::<K, M>(id, params)?)) }
    }
}

/// **One step of a history**.
pub struct Case {
    /// Its name in the report.
    pub name: String,
    /// Its role, an index into [`Plan::roles`].
    pub role: usize,
    /// The step proved.
    pub step: Step,
    /// Each slot's child: an earlier case's proof, or `None` for an empty slot.
    pub children: Vec<Option<usize>>,
    /// Whether it is reported; one that is not is proved once, for its file.
    pub timed: bool,
}

/// A role's prover with its arity and mode erased.
trait Proves {
    /// [`Prover::check`].
    fn check(&self, children: &[Option<&[u8]>], step: &Step) -> Result<(), Error>;
    /// [`Prover::prove`].
    fn prove(&self, children: &[Option<&[u8]>], step: &Step, seed: ProverSeed) -> Result<Vec<u8>, Error>;
}

impl<const K: usize, M: Mode> Proves for Prover<K, M> {
    fn check(&self, children: &[Option<&[u8]>], step: &Step) -> Result<(), Error> {
        Prover::check(self, children.try_into().expect("a child a slot"), step)
    }

    fn prove(&self, children: &[Option<&[u8]>], step: &Step, seed: ProverSeed) -> Result<Vec<u8>, Error> {
        Prover::prove(self, children.try_into().expect("a child a slot"), step, seed)
    }
}

/// **What a cell measures.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// `Family::keygen`.
    Keygen,
    /// The prover's setup with every role's prover, and the verifier's, each
    /// from its directory's bytes.
    Setup,
    /// `Prover::check` of each case.
    Check,
    /// `Prover::prove` of each case.
    Prove,
    /// `Verifier::verify` of each case's proof.
    Decide,
}

impl Stage {
    /// Every stage, in the order a report lists them.
    const ALL: [Self; 5] = [Self::Keygen, Self::Setup, Self::Check, Self::Prove, Self::Decide];

    /// Its name on the command line and in a report.
    fn name(self) -> &'static str {
        match self {
            Self::Keygen => "keygen",
            Self::Setup => "setup",
            Self::Check => "check",
            Self::Prove => "prove",
            Self::Decide => "decide",
        }
    }

    /// The stage named `s`.
    fn named(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|x| x.name() == s)
    }
}

/// A run's wall and CPU seconds.
#[derive(Clone, Copy, Debug, Default)]
struct Time {
    wall: f64,
    cpu: f64,
}

/// One phase of a cold run: its seconds and its peak above the run's start.
#[derive(Clone, Debug)]
struct Phase {
    name: String,
    time: Time,
    peak: usize,
}

/// **One measured thing**: a stage of a workload at a thread count.
#[derive(Clone, Debug)]
struct Record {
    workload: &'static str,
    threads: usize,
    stage: Stage,
    /// What of the stage: a case, a setup.
    what: String,
    /// The first run, counted: a fresh process's.
    cold: Time,
    /// The cold run's peak heap above its start, in bytes.
    peak: usize,
    /// What the cold run left live, its result included.
    kept: usize,
    /// The bytes it reads or writes: a directory, a proof.
    bytes: Option<usize>,
    /// The fastest and the median of the uncounted runs.
    min: Time,
    median: Time,
    phases: Vec<Phase>,
}

/// How a report is written.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Format {
    Table,
    Detail,
    Json,
}

/// A command line, read.
struct Options<'a> {
    workloads: Vec<&'a Workload>,
    stages: Vec<Stage>,
    threads: Vec<usize>,
    reps: usize,
    phases: bool,
    format: Format,
    task_ns: Option<usize>,
    pin: Pin,
}

/// Where a cell's threads run (`--pin`).
#[derive(Clone, PartialEq, Eq)]
enum Pin {
    /// Where the system puts them.
    Free,
    /// On the machine's fastest cores, the fastest first.
    Fastest,
    /// On these cores, in this order.
    Cores(Vec<usize>),
}

impl Options<'_> {
    /// Its cells, in the order they run: a workload's thread counts, a
    /// thread count's stages; each pinned to `cores`, or unpinned if none.
    fn cells(&self, cores: &[usize]) -> Vec<Cell<'_>> {
        let mut cells = Vec::new();
        for &w in &self.workloads {
            for &threads in &self.threads {
                let cell = |&stage| Cell { w, threads, stage, reps: self.reps, phases: self.phases, task_ns: self.task_ns, pin: cores.to_vec() };
                cells.extend(self.stages.iter().map(cell));
            }
        }
        cells
    }
}

/// The usage, over `workloads`, on a machine of `all` threads.
fn usage(workloads: &[Workload], all: usize) -> String {
    let mut s = format!(
        "usage: [WORKLOAD ...] [--stage LIST] [--threads LIST] [--reps N] [--phases] [--format table|detail|json]\n\
         \x20      [--pin fastest|LIST] [--task-ns N]\n\n\
         --stage    of keygen,setup,check,prove,decide (default: all but keygen)\n\
         --threads  thread counts, each its own run (default: 1,{all})\n\
         --reps     timed runs of each thing, after one cold counted run (default: 3)\n\
         --phases   each cold run's phases, by the prover's marks\n\
         --format   table by thread count (default), every figure, or JSON\n\
         --pin      pin thread i to the i-th fastest core, or the i-th of LIST (Linux, Android)\n\
         --task-ns  the least work a parallel task is cut to, in place of the build's\n\nworkloads (default: all):\n"
    );
    for w in workloads {
        s += &format!("  {:<12} {}\n", w.name, w.about);
    }
    s
}

/// `list`'s comma-separated items, each read by `f`.
fn list<T>(list: &str, f: impl Fn(&str) -> Option<T>) -> Result<Vec<T>, String> {
    list.split(',').map(|x| f(x).ok_or_else(|| format!("unknown: {x}"))).collect()
}

/// The command line `args` over `workloads`, on a machine of `all` threads;
/// its error ends in the usage.
fn options<'a>(workloads: &'a [Workload], args: &[String], all: usize) -> Result<Options<'a>, String> {
    parse(workloads, args, all).map_err(|e| format!("{e}\n\n{}", usage(workloads, all)))
}

fn parse<'a>(workloads: &'a [Workload], args: &[String], all: usize) -> Result<Options<'a>, String> {
    let mut o = Options {
        workloads: Vec::new(),
        stages: vec![Stage::Setup, Stage::Check, Stage::Prove, Stage::Decide],
        threads: if all == 1 { vec![1] } else { vec![1, all] },
        reps: 3,
        phases: false,
        format: Format::Table,
        task_ns: None,
        pin: Pin::Free,
    };
    let mut args = args.iter();
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{a} takes a value"));
        match a.as_str() {
            "--stage" => o.stages = list(value()?, Stage::named)?,
            "--threads" => o.threads = list(value()?, |x| x.parse().ok().filter(|&t| t > 0))?,
            "--reps" => o.reps = value()?.parse().ok().filter(|&r| r > 0).ok_or("--reps takes a count")?,
            "--phases" => o.phases = true,
            "--task-ns" => o.task_ns = Some(value()?.parse().ok().filter(|&ns| ns > 0).ok_or("--task-ns takes nanoseconds")?),
            "--pin" => {
                o.pin = match value()?.as_str() {
                    "fastest" => Pin::Fastest,
                    cores => Pin::Cores(list(cores, |x| x.parse().ok())?),
                }
            }
            "--format" => {
                o.format = match value()?.as_str() {
                    "table" => Format::Table,
                    "detail" => Format::Detail,
                    "json" => Format::Json,
                    f => return Err(format!("unknown format: {f}")),
                }
            }
            name => o.workloads.push(workloads.iter().find(|w| w.name == name).ok_or_else(|| format!("unknown: {name}"))?),
        }
    }
    if o.workloads.is_empty() {
        o.workloads = workloads.iter().collect();
    }
    Ok(o)
}
