//! **The bench for a browser page** (`morps-bench/wasm`, README.md,
//! "Bench"), which has no processes, files or command line: the page hands
//! the command line's words in, runs each of [`cells`] in a worker of its
//! own ([`cell`], on the pool the worker started), and has [`report`] write
//! the same report from their outputs. A worker's module is fresh, as a
//! process is. The clock is the page's
//! (`morps_core::testing::meter::install_clock`), and there is no CPU time.

use std::fmt::Write as _;

use crate::{Cell, Options, Pin, Workload, cell as one, options, report};

/// `o`, refused if it pins: a page cannot place its workers.
fn unpinned(o: Options<'_>) -> Result<Options<'_>, String> {
    if o.pin == Pin::Free { Ok(o) } else { Err("--pin: a page cannot pin its workers".into()) }
}

/// **The cells of the command line `args`**, a line a cell, its words
/// tab-separated: what [`cell`] takes, and its first word the workload
/// whose key directory it reads.
///
/// # Errors
///
/// What is wrong with `args`, then the usage; for `--help`, the usage.
pub fn cells(workloads: &[Workload], args: &[String], all: usize) -> Result<String, String> {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        return Err(crate::usage(workloads, all));
    }
    Ok(unpinned(options(workloads, args, all)?)?.cells(&[]).iter().fold(String::new(), |mut s, c| {
        writeln!(s, "{}", c.args().join("\t")).expect("a string");
        s
    }))
}

/// **One cell measured**, the line `cell` of [`cells`], over its workload's
/// key directory `keys`: its output.
///
/// # Errors
///
/// If `cell` is no line of [`cells`].
pub fn cell(workloads: &[Workload], cell: &str, keys: &[u8]) -> Result<String, String> {
    let words: Vec<&str> = cell.split('\t').collect();
    Ok(Cell::named(workloads, &words).ok_or_else(|| format!("not a cell: {cell}"))?.measure(keys))
}

/// **The report** of the command line `args`: `outputs` is each cell's
/// output in the order of [`cells`], each ended by a line `END`.
///
/// # Errors
///
/// What is wrong with `args`, or an output that does not parse.
pub fn report(workloads: &[Workload], args: &[String], all: usize, outputs: &str) -> Result<String, String> {
    let o = unpinned(options(workloads, args, all)?)?;
    let mut records = Vec::new();
    for (c, out) in o.cells(&[]).iter().zip(outputs.split("END\n")) {
        records.extend(one::read(c.w.name, c.threads, c.stage, out).ok_or("a cell's output did not parse")?);
    }
    Ok(report::write(&o, &records, "worker", &[], None))
}
