//! **When a parallel region is worth cutting.** A prover region that a
//! Fiat–Shamir round brackets on both sides runs alone: the pool idles
//! before it and after it, so a region pays its fan-out and its wake-ups
//! out of its own work, and a small one runs slower cut than on the
//! calling thread. So a region is cut only
//! when it holds at least two tasks of [`TASK_NS`] of work, and each task
//! takes at least that much; a region under it runs inline on the
//! calling thread.
//!
//! The work is an estimate a call site makes: its item count times the
//! single-thread cost of an item, measured at that site on a carry-less
//! multiply. Nothing here changes a value — every region it governs
//! computes the same entries (or an XOR sum, which no grouping can
//! change) cut or not.

/// The least single-thread work, in nanoseconds, a rayon task is cut to:
/// 32 µs on a carry-less multiply, and 8 µs on the software field
/// ([`crate::cmul::SOFTWARE`], wasm). The call sites' item costs are
/// measured with the multiply, so on the software field a region holds
/// several times its estimate and the native value would leave paying
/// regions serial.
pub const TASK_NS: usize = if crate::cmul::SOFTWARE { 8_000 } else { 32_000 };

/// The task size in force: [`TASK_NS`].
#[cfg(not(feature = "testing"))]
fn task_ns() -> usize {
    TASK_NS
}

/// A measurement's task size, where it set one ([`set_task_ns`]).
#[cfg(feature = "testing")]
static MEASURED_TASK_NS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(TASK_NS);

/// **Set the task size for this process**, in place of [`TASK_NS`]: for a
/// measurement of where the threshold pays on a machine, under `testing`
/// only. A library build's is the constant.
#[cfg(feature = "testing")]
pub fn set_task_ns(ns: usize) {
    MEASURED_TASK_NS.store(ns.max(1), std::sync::atomic::Ordering::Relaxed);
}

/// The task size in force: [`TASK_NS`], or the one a measurement set.
#[cfg(feature = "testing")]
fn task_ns() -> usize {
    MEASURED_TASK_NS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Tasks a thread is offered at most, so a region's tasks balance when
/// they run unevenly.
const TASKS_PER_THREAD: usize = 4;

/// The least items a task of a region takes — its `with_min_len`, or its
/// `par_chunks` size — when the region holds `n` items and `work_ns`
/// nanoseconds of single-thread work in all: all `n` of them (one task,
/// which rayon runs inline on the calling thread) when the work is under
/// two tasks of [`TASK_NS`] ([`worth`]); otherwise enough that a task
/// holds about [`TASK_NS`] of work and no thread is offered more than
/// four.
pub fn min_len(n: usize, work_ns: usize) -> usize {
    if !worth(work_ns) {
        return n.max(1);
    }
    let by_work = n.saturating_mul(task_ns()).div_ceil(work_ns);
    let by_threads = n.div_ceil(TASKS_PER_THREAD * rayon::current_num_threads());
    by_work.max(by_threads).clamp(1, n.max(1))
}

/// Whether a region of `work_ns` single-thread nanoseconds is cut at all
/// ([`min_len`]'s threshold), for a call site that runs a different
/// serial loop rather than one task.
pub fn worth(work_ns: usize) -> bool {
    rayon::current_num_threads() > 1 && work_ns >= 2 * task_ns()
}
