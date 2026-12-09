//! **The bench as a command**: [`main`], which keeps each workload's key
//! directory in the system's temporary directory and runs every cell in a
//! process of its own, on a rayon pool of the cell's thread count, its
//! threads pinned to cores where the command line asks (`--pin`).

use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};

use morps::KeyDir;

use crate::{Cell, Pin, Record, Workload, cell, options, report, usage};

/// **`w`'s key directory, kept**: the file under the system's temporary
/// directory when the family's check accepts it, else keygen'd and written.
fn kept_keys(w: &Workload) -> PathBuf {
    let dir = std::env::temp_dir().join("morps-bench");
    let path = dir.join(format!("{}.keys", w.name));
    let mut family = ((w.plan)().family)();
    let kept = std::fs::read(&path).ok().and_then(|b| KeyDir::decode(&b).ok());
    if kept.is_some_and(|keys| family.check(&keys) == Ok(true)) {
        return path;
    }
    eprintln!("{}: keygen (kept at {})", w.name, path.display());
    let keys = family.keygen().unwrap_or_else(|e| panic!("{}: keygen: {e}", w.name));
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    std::fs::create_dir_all(&dir)
        .and_then(|()| std::fs::write(&tmp, keys.encode()))
        .and_then(|()| std::fs::rename(&tmp, &path))
        .expect("the directory is kept");
    path
}

/// The cell `c` in a process of its own, over the directory at `keys`: its
/// records.
fn spawned(c: &Cell<'_>, keys: &Path) -> Result<Vec<Record>, String> {
    let at = format!("{}: {} at {} thread{}", c.w.name, c.stage.name(), c.threads, if c.threads == 1 { "" } else { "s" });
    eprintln!("{at}");
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let out = Command::new(exe).arg("--cell").args(c.args()).arg(keys).stderr(Stdio::inherit()).output().map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(format!("{at} failed"));
    }
    cell::read(c.w.name, c.threads, c.stage, &String::from_utf8_lossy(&out.stdout)).ok_or_else(|| "a cell's output did not parse".into())
}

/// **A cell's process** over `args`: the cell's own ([`Cell::args`]), then
/// the kept directory's path. Its output is the cell's.
fn cell_main(workloads: &[Workload], args: &[String]) -> ExitCode {
    let Some((keys, args)) = args.split_last() else { return ExitCode::FAILURE };
    let Some(c) = Cell::named(workloads, args) else { return ExitCode::FAILURE };
    let keys = std::fs::read(Path::new(keys)).expect("the kept directory");
    // This thread is the pool's first, so a pinned cell's serial work is on
    // its first core.
    let on = c.pin.clone();
    let pinned = move |thread: usize| {
        if !on.is_empty() {
            pin(on[thread % on.len()]);
        }
    };
    pinned(0);
    let _pool = rayon::ThreadPoolBuilder::new().num_threads(c.threads).use_current_thread().start_handler(pinned).build().expect("the cell's pool");
    print!("{}", c.measure(&keys));
    ExitCode::SUCCESS
}

/// Pin the calling thread to `core`.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn pin(core: usize) {
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    unsafe { libc::CPU_SET(core, &mut set) };
    let done = unsafe { libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &set) };
    assert_eq!(done, 0, "core {core} takes this thread");
}

/// Pinning is Linux's and Android's ([`cores`] refuses it elsewhere).
#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn pin(_core: usize) {}

/// **The cores `pin` names**: its own, or every core by its top frequency
/// (`cpuinfo_max_freq`), the fastest first and the higher index first among
/// equals; none for unpinned.
fn cores(pin: &Pin) -> Result<Vec<usize>, String> {
    if *pin != Pin::Free && !cfg!(any(target_os = "linux", target_os = "android")) {
        return Err("--pin: pinning a thread needs Linux or Android".into());
    }
    Ok(match pin {
        Pin::Free => Vec::new(),
        Pin::Cores(cores) => cores.clone(),
        Pin::Fastest => {
            let freq = |c: usize| std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq")).ok()?.trim().parse::<u64>().ok();
            let mut by: Vec<(u64, usize)> = (0..).map_while(|c| Some((freq(c)?, c))).collect();
            if by.is_empty() {
                return Err("--pin fastest: no core says its top frequency; name the cores".into());
            }
            by.sort_by(|a, b| b.cmp(a));
            by.into_iter().map(|(_, c)| c).collect()
        }
    })
}

/// The machine's one-minute load, if it says.
fn load() -> Option<f64> {
    let mut l = [0f64; 1];
    (unsafe { libc::getloadavg(l.as_mut_ptr(), 1) } == 1).then_some(l[0])
}

/// **A bench binary's `main`** over `workloads`: the command line read
/// (`--help` for it), every cell run and the report printed.
pub fn main(workloads: &[Workload]) -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let all = std::thread::available_parallelism().map_or(1, usize::from);
    if args.first().is_some_and(|a| a == "--cell") {
        return cell_main(workloads, &args[1..]);
    }
    if args.iter().any(|a| a == "--help" || a == "-h") {
        print!("{}", usage(workloads, all));
        return ExitCode::SUCCESS;
    }
    let o = match options(workloads, &args, all) {
        Ok(o) => o,
        Err(e) => {
            eprint!("{e}");
            return ExitCode::FAILURE;
        }
    };
    let cores = match cores(&o.pin) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    let load = load();
    let mut records = Vec::new();
    let mut keys: Option<(&str, PathBuf)> = None;
    for c in o.cells(&cores) {
        if keys.as_ref().is_none_or(|k| k.0 != c.w.name) {
            keys = Some((c.w.name, kept_keys(c.w)));
        }
        match spawned(&c, &keys.as_ref().expect("set above").1) {
            Ok(r) => records.extend(r),
            Err(e) => {
                eprintln!("{e}");
                return ExitCode::FAILURE;
            }
        }
    }
    print!("{}", report::write(&o, &records, "process", &cores, load));
    ExitCode::SUCCESS
}
