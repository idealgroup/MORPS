//! **A level's prover, metered**: the heap the prover's own run takes,
//! between the marks `fixed_point.prove` and `fixed_point.proved` that
//! `morps_snark::recursion::setup` places around the proof, and around
//! it the prover's setup and the whole level step ([`single_threaded`]),
//! read from the binary's counting allocator
//! ([`morps_core::testing::meter`]). Each figure is a peak above the live
//! heap at its own stage's start: what the harness built before it
//! (fixtures, children, caches) is the base and does not count. Shared by
//! path by the binaries that install the
//! allocator: `fixed_point.rs` and `prover_memory.rs`
//! (`docs/prover-cost.md` §8).

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use morps_core::testing::meter::{self, mib};

/// The prover's bracket, as the phase marks open and close it: the heap
/// it entered with, its peak, its CPU time, its wall time and the CPU time
/// of its opening's grind (the phase `pcs.open.grind` opens, whose nonce
/// count the transcript sets, `docs/prover-cost.md` §7).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Meter {
    pub base: usize,
    pub peak: usize,
    pub cpu: f64,
    pub wall: f64,
    pub grind: f64,
}

impl Meter {
    /// The proof's own peak: bytes above the heap it entered with.
    pub fn above(&self) -> usize {
        self.peak - self.base
    }

    /// Its CPU time less its grind's.
    pub fn less_grind(&self) -> f64 {
        self.cpu - self.grind
    }
}

/// The meter, the CPU seconds and the instant the bracket opened at.
static METER: Mutex<(Meter, f64, Option<Instant>)> = Mutex::new((Meter { base: 0, peak: 0, cpu: 0.0, wall: 0.0, grind: 0.0 }, 0.0, None));

/// The CPU seconds the open grind phase started at, inside the bracket.
static GRIND: Mutex<Option<f64>> = Mutex::new(None);

/// The allocator's run peak as the last prove mark found it, before
/// restarting the run: a stage around the proof ([`stage`]) reads its peak
/// as the larger of this and the run peak at its end.
static OUTER: AtomicUsize = AtomicUsize::new(0);

/// **The phase handler** (`morps_core::probe::install`): the prove mark
/// restarts the allocator's run at the live heap, the proved mark reads
/// its peak; the grind's phase is timed from its mark to the next.
pub fn on_mark(label: &'static str) {
    if let Some(t) = GRIND.lock().expect("the grind").take() {
        METER.lock().expect("the meter").0.grind += meter::cpu_secs() - t;
    }
    match label {
        "fixed_point.prove" => {
            OUTER.fetch_max(meter::run_peak(), Ordering::Relaxed);
            let base = meter::start_run();
            *METER.lock().expect("the meter") = (Meter { base, peak: base, ..Meter::default() }, meter::cpu_secs(), Some(Instant::now()));
        }
        "fixed_point.proved" => {
            let mut m = METER.lock().expect("the meter");
            let cpu = meter::cpu_secs() - m.1;
            m.0.peak = meter::run_peak();
            m.0.cpu = cpu;
            m.0.wall = m.2.map_or(0.0, |t| t.elapsed().as_secs_f64());
            m.2 = None;
        }
        "pcs.open.grind" if METER.lock().expect("the meter").2.is_some() => *GRIND.lock().expect("the grind") = Some(meter::cpu_secs()),
        _ => {}
    }
}

/// The last bracket closed.
pub fn last() -> Meter {
    METER.lock().expect("the meter").0
}

/// **`f`, metered**: its result, its peak above the live heap it started
/// at, and what it left live (its result included). A proof inside it
/// keeps its own bracket ([`last`]).
fn stage<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    let base = meter::start_run();
    OUTER.store(base, Ordering::Relaxed);
    let t = f();
    let peak = meter::run_peak().max(OUTER.load(Ordering::Relaxed));
    let kept = meter::live().checked_sub(base).expect("a stage freed what it did not hold");
    (t, peak - base, kept)
}

/// One run of a setup and a level step through it: the setup's peak, what
/// it keeps and its CPU seconds, the step's peak, and the step's proof
/// ([`Meter`]), every peak above its own stage's start.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stages {
    pub setup_peak: usize,
    pub setup_kept: usize,
    pub setup_cpu: f64,
    pub step_peak: usize,
    pub proof: Meter,
}

/// **`runs` runs of `setup`, then `step` through it**, each on a fresh
/// thread that is the one thread of its own rayon pool, joined before the
/// next run starts. So what the prover allocates does not depend on the
/// machine's thread count or on scheduling, and each run starts as a fresh
/// prover process's thread does, the last run's setup freed before this
/// one's base is read. The handler must be installed.
pub fn single_threaded<S, T>(runs: usize, setup: impl Fn() -> S + Sync, step: impl Fn(&S) -> T + Sync) -> Vec<Stages> {
    (0..runs)
        .map(|_| {
            std::thread::scope(|scope| {
                scope
                    .spawn(|| {
                        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).use_current_thread().build().expect("a pool of this thread");
                        pool.install(|| {
                            let cpu = meter::cpu_secs();
                            let (s, setup_peak, setup_kept) = stage(&setup);
                            let setup_cpu = meter::cpu_secs() - cpu;
                            let (t, step_peak, _) = stage(|| step(&s));
                            drop((t, s));
                            Stages { setup_peak, setup_kept, setup_cpu, step_peak, proof: last() }
                        })
                    })
                    .join()
                    .expect("the run")
            })
        })
        .collect()
}

/// **What a run is held to**: each [`Stages`] figure's recorded value.
pub struct Budget {
    pub setup_peak: usize,
    pub setup_kept: usize,
    pub step_peak: usize,
    pub proof_peak: usize,
}

/// **Every stage against its recorded value**: each figure is the same in
/// every run, and within `headroom` of its record, either way. A rise past
/// the headroom is a regression; a fall past it is a budget left too loose.
/// Either way the record moves in the same change, which says which phase
/// moved and why (`AGENTS.md` §8).
pub fn assert_budget(what: &str, runs: &[Stages], recorded: &Budget, headroom: usize) {
    for (i, r) in runs.iter().enumerate() {
        eprintln!(
            "{what} run {i}: setup peak {} kept {} step peak {} proof peak {} bytes (MiB {:.3} / {:.3} / {:.3} / {:.3}); proof start {:.1} MiB, {:.3} s CPU; setup {:.1} ms CPU",
            r.setup_peak,
            r.setup_kept,
            r.step_peak,
            r.proof.above(),
            mib(r.setup_peak),
            mib(r.setup_kept),
            mib(r.step_peak),
            mib(r.proof.above()),
            mib(r.proof.base),
            r.proof.cpu,
            r.setup_cpu * 1e3
        );
    }
    let figures = |r: &Stages| [r.setup_peak, r.setup_kept, r.step_peak, r.proof.above()];
    let first = figures(&runs[0]);
    assert!(
        runs.iter().all(|r| figures(r) == first),
        "{what}: the figures are not reproducible over {} runs: {:?}",
        runs.len(),
        runs.iter().map(figures).collect::<Vec<_>>()
    );
    let names = ["the setup's peak", "what the setup keeps", "the level step's peak", "the proof's peak"];
    let records = [recorded.setup_peak, recorded.setup_kept, recorded.step_peak, recorded.proof_peak];
    let mut moved = Vec::new();
    for ((name, measured), rec) in names.into_iter().zip(first).zip(records) {
        if measured > rec + headroom {
            moved.push(format!(
                "{name} grew: measured {measured} bytes ({:.3} MiB), recorded {rec} ({:.3} MiB), budget {} ({:.3} MiB)",
                mib(measured),
                mib(rec),
                rec + headroom,
                mib(rec + headroom)
            ));
        } else if measured + headroom < rec {
            moved.push(format!(
                "{name} fell: measured {measured} bytes ({:.3} MiB), recorded {rec} ({:.3} MiB), more than the {headroom}-byte \
                 headroom below it: lower the record to {measured} in the same change, so the budget stays tight",
                mib(measured),
                mib(rec)
            ));
        }
    }
    assert!(
        moved.is_empty(),
        "{what}:\n  {}\nThe prover's memory must not grow: find the phase that grew (`mem_phases level`, `mem_phases setup`) \
         and fix it, or, if the growth is meant, record the new value with the phase that grew and why, as for a moved pin \
         (AGENTS.md §8, docs/prover-cost.md §8).",
        moved.join("\n  ")
    );
}
