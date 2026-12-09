//! **A measurement binary's meter**: a counting global allocator, the
//! process's CPU time and peak resident set, and a phase table driven by
//! [`crate::probe`] marks. The binary installs both itself:
//!
//! ```ignore
//! #[global_allocator]
//! static ALLOC: morps_core::testing::meter::Counting = morps_core::testing::meter::Counting;
//!
//! morps_core::probe::install(morps_core::testing::meter::on_mark);
//! ```
//!
//! The allocator is `dlmalloc`, counted: it keeps the live bytes and two high-water marks: the
//! phase's, restarted at every mark, and the run's, restarted by
//! [`start_run`]. It takes no lock, so a phase handler may allocate under
//! its own.

use std::alloc::{GlobalAlloc, Layout};

/// The allocator counted: `dlmalloc`, which on wasm32 is the system's own
/// (the crate's global one takes no lock under wasm threads).
#[cfg(not(target_arch = "wasm32"))]
use dlmalloc::GlobalDlmalloc;
#[cfg(target_arch = "wasm32")]
use std::alloc::System as GlobalDlmalloc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PHASE_PEAK: AtomicUsize = AtomicUsize::new(0);
static RUN_PEAK: AtomicUsize = AtomicUsize::new(0);
static COUNTING: AtomicBool = AtomicBool::new(true);
static BLOCKS: AtomicUsize = AtomicUsize::new(0);

/// **The counting allocator**: [`GlobalDlmalloc`], which reuses a freed
/// block where the platform's allocator may leave it resident, with
/// the live bytes and the two high-water marks kept beside it.
pub struct Counting;

#[inline]
fn grew(by: usize) {
    BLOCKS.fetch_add(1, Ordering::Relaxed);
    if !COUNTING.load(Ordering::Relaxed) {
        return;
    }
    let c = LIVE.fetch_add(by, Ordering::Relaxed) + by;
    PHASE_PEAK.fetch_max(c, Ordering::Relaxed);
    RUN_PEAK.fetch_max(c, Ordering::Relaxed);
}

#[inline]
fn shrank(by: usize) {
    if COUNTING.load(Ordering::Relaxed) {
        LIVE.fetch_sub(by, Ordering::Relaxed);
    }
}

unsafe impl GlobalAlloc for Counting {
    #[inline]
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { GlobalDlmalloc.alloc(l) };
        if !p.is_null() {
            grew(l.size());
        }
        p
    }
    #[inline]
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = unsafe { GlobalDlmalloc.alloc_zeroed(l) };
        if !p.is_null() {
            grew(l.size());
        }
        p
    }
    #[inline]
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { GlobalDlmalloc.dealloc(p, l) };
        BLOCKS.fetch_sub(1, Ordering::Relaxed);
        shrank(l.size());
    }
    #[inline]
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        let q = unsafe { GlobalDlmalloc.realloc(p, l, new) };
        if !q.is_null() {
            if new >= l.size() {
                BLOCKS.fetch_sub(1, Ordering::Relaxed);
                grew(new - l.size());
            } else {
                shrank(l.size() - new);
            }
        }
        q
    }
}

/// Live heap bytes.
pub fn live() -> usize {
    LIVE.load(Ordering::Relaxed)
}

/// Live heap blocks: allocations not yet freed.
pub fn blocks() -> usize {
    BLOCKS.load(Ordering::Relaxed)
}

/// The run's high-water mark since [`start_run`].
pub fn run_peak() -> usize {
    RUN_PEAK.load(Ordering::Relaxed)
}

/// **Start a run**: both high-water marks restart at the live bytes,
/// which are returned (the run's base).
pub fn start_run() -> usize {
    let base = live();
    PHASE_PEAK.store(base, Ordering::Relaxed);
    RUN_PEAK.store(base, Ordering::Relaxed);
    base
}

/// **Stop counting**, for the rest of the process: allocation-heavy
/// phases timed without the atomics. Every byte count reads as it stood.
pub fn stop_counting() {
    COUNTING.store(false, Ordering::Relaxed);
}

/// Bytes in MiB.
pub fn mib(bytes: usize) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

/// The clock [`wall_secs`] reads, where one is installed.
static CLOCK: OnceLock<fn() -> f64> = OnceLock::new();

/// **Install the wall clock** `now`, in seconds: for a target without
/// [`Instant`] (wasm32 in a browser), before the first [`wall_secs`].
pub fn install_clock(now: fn() -> f64) {
    let _ = CLOCK.set(now);
}

/// Wall seconds since an arbitrary start: the installed clock's, else
/// [`Instant`]'s since the first read.
pub fn wall_secs() -> f64 {
    static START: OnceLock<Instant> = OnceLock::new();
    CLOCK.get().map_or_else(|| START.get_or_init(Instant::now).elapsed().as_secs_f64(), |now| now())
}

#[cfg(not(target_arch = "wasm32"))]
fn rusage() -> Option<libc::rusage> {
    let mut u: libc::rusage = unsafe { std::mem::zeroed() };
    (unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) } == 0).then_some(u)
}

/// Process CPU time, user plus system, all threads, in seconds (zero if
/// `getrusage` fails, and on wasm32, which has none).
#[cfg(target_arch = "wasm32")]
pub fn cpu_secs() -> f64 {
    0.0
}

/// Process CPU time, user plus system, all threads, in seconds (zero if
/// `getrusage` fails, and on wasm32, which has none).
#[cfg(not(target_arch = "wasm32"))]
pub fn cpu_secs() -> f64 {
    let t = |v: libc::timeval| v.tv_sec as f64 + v.tv_usec as f64 * 1e-6;
    rusage().map_or(0.0, |u| t(u.ru_utime) + t(u.ru_stime))
}

/// Process peak resident set, in bytes (zero if `getrusage` fails).
/// `ru_maxrss` is bytes on Darwin and kilobytes on Linux.
#[cfg(not(target_arch = "wasm32"))]
pub fn peak_rss() -> u64 {
    rusage().map_or(0, |u| {
        let m = u.ru_maxrss as u64;
        if cfg!(target_os = "macos") { m } else { m * 1024 }
    })
}

// ---------------------------------------------------------- phase table

/// **One closed phase**: its name, its high-water mark of live bytes,
/// the live bytes at its end, its wall time and its process CPU time
/// (user plus system, all threads).
pub struct Row {
    /// The phase's name.
    pub name: &'static str,
    /// Its high-water mark of live bytes.
    pub peak: usize,
    /// The live bytes at its end.
    pub end: usize,
    /// Its wall time, in seconds.
    pub secs: f64,
    /// Its process CPU time, in seconds.
    pub cpu: f64,
}

struct Table {
    rows: Vec<Row>,
    open: Option<(&'static str, f64, f64)>,
}

static TABLE: Mutex<Table> = Mutex::new(Table { rows: Vec::new(), open: None });

/// **The phase table's probe handler**: a mark closes the phase it found
/// open and opens the one it names (none for `""`), restarting the
/// phase's high-water mark.
pub fn on_mark(label: &'static str) {
    let now = wall_secs();
    let cpu = cpu_secs();
    let end = live();
    let peak = PHASE_PEAK.load(Ordering::Relaxed);
    let mut t = TABLE.lock().expect("the phase table");
    if let Some((name, start, cpu0)) = t.open.take() {
        t.rows.push(Row { name, peak, end, secs: now - start, cpu: cpu - cpu0 });
    }
    if !label.is_empty() {
        t.open = Some((label, wall_secs(), cpu_secs()));
    }
    PHASE_PEAK.store(live(), Ordering::Relaxed);
}

/// **The closed phases**, the open one closed first; the table is left
/// empty.
pub fn take_rows() -> Vec<Row> {
    on_mark("");
    let mut t = TABLE.lock().expect("the phase table");
    std::mem::take(&mut t.rows)
}
