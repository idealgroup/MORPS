//! **One cell**: a stage of a workload at a thread count, in a process (in
//! a browser, a worker) of its own. Each thing the stage measures runs once cold under the counting
//! allocator, for its peak above its own start and its phases, then, the
//! counting stopped, `reps` times for its times. What a stage needs first
//! (the setup before a proof, the proofs before a verdict) runs before and
//! is not measured. The cell's output is one line a record, for [`read`].

use std::cell::RefCell;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, Ordering};

use morps::{KeyDir, ProverSeed, Setup, Verifier};
use morps_core::testing::meter;

use crate::{Phase, Plan, Proves, Record, Stage, Time, Workload};

/// Whether the phase table is open: on over a cold run, under `--phases`.
static PHASES: AtomicBool = AtomicBool::new(false);

/// The probe's handler: the meter's phase table, while it is open.
fn on_mark(label: &'static str) {
    if PHASES.load(Ordering::Relaxed) {
        meter::on_mark(label);
    }
}

/// One thing a stage measures.
struct Op<'a> {
    what: String,
    /// Whether it is reported and timed; else it runs once, for what it leaves.
    report: bool,
    /// One run, to the bytes it reads or writes.
    run: Box<dyn FnMut() -> Option<usize> + 'a>,
}

/// `f`'s wall and CPU seconds, and its result.
fn timed<T>(f: impl FnOnce() -> T) -> (T, Time) {
    let (t, c) = (meter::wall_secs(), meter::cpu_secs());
    let r = f();
    (r, Time { wall: meter::wall_secs() - t, cpu: meter::cpu_secs() - c })
}

/// The cold run's phases above `base`, one a label in the order first seen.
fn phases(base: usize) -> Vec<Phase> {
    let mut by: Vec<Phase> = Vec::new();
    for r in meter::take_rows() {
        let peak = r.peak.saturating_sub(base);
        match by.iter_mut().find(|p| p.name == r.name) {
            Some(p) => {
                p.time.wall += r.secs;
                p.time.cpu += r.cpu;
                p.peak = p.peak.max(peak);
            }
            None => by.push(Phase { name: r.name.into(), time: Time { wall: r.secs, cpu: r.cpu }, peak }),
        }
    }
    by
}

/// The fastest and the median of `runs`, each figure on its own.
fn summary(runs: &[Time]) -> (Time, Time) {
    let of = |f: fn(&Time) -> f64| {
        let mut v: Vec<f64> = runs.iter().map(f).collect();
        v.sort_by(f64::total_cmp);
        (v[0], v[v.len() / 2])
    };
    let (wall, cpu) = (of(|t| t.wall), of(|t| t.cpu));
    (Time { wall: wall.0, cpu: cpu.0 }, Time { wall: wall.1, cpu: cpu.1 })
}

/// **`ops` measured**: each once cold and counted, in order, then each
/// reported one `reps` times uncounted; a line a record.
fn bench(mut ops: Vec<Op<'_>>, reps: usize, with_phases: bool) -> String {
    let mut cold = Vec::new();
    for op in &mut ops {
        let base = meter::start_run();
        if with_phases && op.report {
            PHASES.store(true, Ordering::Relaxed);
            meter::on_mark("(before the first mark)");
        }
        let (bytes, time) = timed(&mut op.run);
        let (peak, kept) = (meter::run_peak() - base, meter::live().saturating_sub(base));
        PHASES.store(false, Ordering::Relaxed);
        cold.push((time, peak, kept, bytes, phases(base)));
    }
    meter::stop_counting();
    let mut runs = vec![Vec::new(); ops.len()];
    for _ in 0..reps {
        for (op, runs) in ops.iter_mut().zip(&mut runs).filter(|(op, _)| op.report) {
            runs.push(timed(&mut op.run).1);
        }
    }
    let mut out = String::new();
    for ((op, (time, peak, kept, bytes, phases)), runs) in ops.iter().zip(cold).zip(runs).filter(|((op, _), _)| op.report) {
        let (min, median) = summary(&runs);
        let bytes = bytes.map_or("-".into(), |b| b.to_string());
        let f = [time.wall, time.cpu, min.wall, min.cpu, median.wall, median.cpu].map(|x| x.to_string()).join("\t");
        writeln!(out, "R\t{}\t{peak}\t{kept}\t{bytes}\t{f}", op.what).expect("a string");
        for p in phases {
            writeln!(out, "P\t{}\t{}\t{}\t{}", p.name, p.peak, p.time.wall, p.time.cpu).expect("a string");
        }
    }
    out
}

/// **A cell's records** from its output `out`, or `None` if a line is off.
pub(crate) fn read(workload: &'static str, threads: usize, stage: Stage, out: &str) -> Option<Vec<Record>> {
    let mut records: Vec<Record> = Vec::new();
    for line in out.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let secs = |i: usize| f.get(i)?.parse::<f64>().ok();
        let time = |i: usize| Some(Time { wall: secs(i)?, cpu: secs(i + 1)? });
        match f[0] {
            "R" if f.len() == 11 => records.push(Record {
                workload,
                threads,
                stage,
                what: f[1].into(),
                peak: f[2].parse().ok()?,
                kept: f[3].parse().ok()?,
                bytes: f[4].parse().ok(),
                cold: time(5)?,
                min: time(7)?,
                median: time(9)?,
                phases: Vec::new(),
            }),
            "P" if f.len() == 5 => records.last_mut()?.phases.push(Phase { name: f[1].into(), peak: f[2].parse().ok()?, time: time(3)? }),
            _ => return None,
        }
    }
    Some(records)
}

/// The seed of case `n`'s proof.
fn seed(n: usize) -> ProverSeed {
    ProverSeed::pinned(0xbe7c).child("bench", n as u64)
}

/// A plan's trusting setup from its directory's bytes, with every role's
/// prover: what a prover process builds before its first proof.
fn provers(plan: &Plan, keys: &[u8]) -> Vec<Box<dyn Proves>> {
    let setup = Setup::new(KeyDir::decode(keys).expect("the directory decodes"), &plan.label).expect("the setup");
    plan.roles.iter().map(|r| (r.make)(&setup, r.id, &plan.params).unwrap_or_else(|e| panic!("{}'s prover: {e}", r.name))).collect()
}

/// A plan's verifier from its verifier directory's bytes.
fn verifier(plan: &Plan, keys: &[u8]) -> Verifier {
    Verifier::new(&KeyDir::decode(keys).expect("the directory decodes"), &plan.label, &plan.params).expect("the verifier")
}

/// The history of `plan` over its provers: its proof files, as far as proved.
struct History<'a> {
    plan: &'a Plan,
    provers: Vec<Box<dyn Proves>>,
    files: RefCell<Vec<Vec<u8>>>,
}

impl History<'_> {
    /// `f` over case `n`'s prover and its children's files.
    fn over<T>(&self, n: usize, f: impl FnOnce(&dyn Proves, &[Option<&[u8]>]) -> T) -> T {
        let c = &self.plan.cases[n];
        let files = self.files.borrow();
        let children: Vec<Option<&[u8]>> = c.children.iter().map(|i| i.map(|i| &files[i][..])).collect();
        f(&*self.provers[c.role], &children)
    }

    /// Case `n` proved, its file kept; the file's length.
    fn prove(&self, n: usize) -> usize {
        let c = &self.plan.cases[n];
        let file = self.over(n, |p, children| p.prove(children, &c.step, seed(n))).unwrap_or_else(|e| panic!("{}: {e}", c.name));
        let len = file.len();
        let mut files = self.files.borrow_mut();
        match files.get_mut(n) {
            Some(kept) => *kept = file,
            None => files.push(file),
        }
        len
    }

    /// One op a case over `run`, the reported ones the timed cases.
    fn ops<'a>(&'a self, run: impl Fn(usize) -> Option<usize> + Copy + 'a) -> Vec<Op<'a>> {
        let cases = self.plan.cases.iter().enumerate();
        cases.map(|(n, c)| Op { what: format!("{} ({})", c.name, self.plan.roles[c.role].name), report: c.timed, run: Box::new(move || run(n)) }).collect()
    }
}

/// The ops of `stage` over `plan` and its directory's bytes `keys`, measured.
fn run(plan: &Plan, stage: Stage, keys: &[u8], reps: usize, with_phases: bool) -> String {
    fn op<'a>(what: &str, run: impl FnMut() -> Option<usize> + 'a) -> Op<'a> {
        Op { what: what.into(), report: true, run: Box::new(run) }
    }
    let for_verifier = || KeyDir::decode(keys).expect("the directory decodes").for_verifier().encode();
    if stage == Stage::Keygen {
        let keygen = || {
            ((plan.family)()).keygen().expect("keygen");
            Some(keys.len())
        };
        return bench(vec![op("family", keygen)], reps, with_phases);
    }
    if stage == Stage::Setup {
        let vkeys = for_verifier();
        // A setup is kept until the next is built, as a process keeps its own.
        let (mut p, mut v) = (None, None);
        let prover = || {
            p = Some(provers(plan, keys));
            Some(keys.len())
        };
        let verify = || {
            v = Some(verifier(plan, &vkeys));
            Some(vkeys.len())
        };
        return bench(vec![op("prover", prover), op("verifier", verify)], reps, with_phases);
    }
    let h = History { plan, provers: provers(plan, keys), files: RefCell::new(Vec::new()) };
    if stage == Stage::Prove {
        return bench(h.ops(|n| Some(h.prove(n))), reps, with_phases);
    }
    for n in 0..plan.cases.len() {
        h.prove(n);
    }
    if stage == Stage::Check {
        let check = |n: usize| {
            let c = &plan.cases[n];
            h.over(n, |p, children| p.check(children, &c.step)).unwrap_or_else(|e| panic!("{}: {e}", c.name));
            None
        };
        return bench(h.ops(check).into_iter().filter(|op| op.report).collect(), reps, with_phases);
    }
    let v = verifier(plan, &for_verifier());
    let files = h.files.borrow();
    let decide = |n: usize| {
        let c = &plan.cases[n];
        v.verify(&files[n], plan.roles[c.role].id, &c.step.state).unwrap_or_else(|e| panic!("{}: {e}", c.name));
        Some(files[n].len())
    };
    bench(h.ops(decide).into_iter().filter(|op| op.report).collect(), reps, with_phases)
}

/// **A cell, named**: what its process or worker is handed.
pub(crate) struct Cell<'a> {
    pub(crate) w: &'a Workload,
    pub(crate) threads: usize,
    pub(crate) stage: Stage,
    pub(crate) reps: usize,
    pub(crate) phases: bool,
    /// The parallel task size it runs at, in place of the build's (`--task-ns`).
    pub(crate) task_ns: Option<usize>,
    /// The cores its threads are pinned to, thread `i` to the `i`-th, the
    /// list repeated; none unpinned (`--pin`).
    pub(crate) pin: Vec<usize>,
}

impl<'a> Cell<'a> {
    /// Its arguments: the workload's name, the thread count, the stage, the
    /// reps, `phases` or not, the task size and the pinned cores (`-` for
    /// none of either).
    pub(crate) fn args(&self) -> [String; 7] {
        let pin: Vec<String> = self.pin.iter().map(usize::to_string).collect();
        [
            self.w.name.into(),
            self.threads.to_string(),
            self.stage.name().into(),
            self.reps.to_string(),
            if self.phases { "phases" } else { "plain" }.into(),
            self.task_ns.map_or("-".into(), |ns| ns.to_string()),
            if pin.is_empty() { "-".into() } else { pin.join(",") },
        ]
    }

    /// The cell of [`Self::args`] over `workloads`.
    pub(crate) fn named<S: AsRef<str>>(workloads: &'a [Workload], args: &[S]) -> Option<Self> {
        let [name, threads, stage, reps, phases, task_ns, pin] = args else { return None };
        let w = workloads.iter().find(|w| w.name == name.as_ref())?;
        let (threads, stage, reps) = (threads.as_ref().parse().ok()?, Stage::named(stage.as_ref())?, reps.as_ref().parse().ok()?);
        let task_ns = match task_ns.as_ref() {
            "-" => None,
            ns => Some(ns.parse().ok()?),
        };
        let pin = match pin.as_ref() {
            "-" => Vec::new(),
            cores => cores.split(',').map(|c| c.parse().ok()).collect::<Option<_>>()?,
        };
        Some(Self { w, threads, stage, reps, phases: phases.as_ref() == "phases", task_ns, pin })
    }

    /// **The cell measured** over its directory's bytes `keys`, on the
    /// caller's thread pool: its output.
    pub(crate) fn measure(&self, keys: &[u8]) -> String {
        if self.phases {
            morps_core::probe::install(on_mark);
        }
        if let Some(ns) = self.task_ns {
            morps_field::par::set_task_ns(ns);
        }
        run(&(self.w.plan)(), self.stage, keys, self.reps, self.phases)
    }
}
