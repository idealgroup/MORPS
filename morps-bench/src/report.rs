//! **The report**: the records as a table by thread count, in full, or as
//! JSON; and each cold run's phases, where they were taken.

use std::fmt::Write as _;

use morps_core::testing::meter::mib;

use crate::{Format, Options, Record, Time};

/// Seconds as milliseconds.
fn ms(secs: f64) -> String {
    format!("{:.1}", secs * 1e3)
}

/// `cells` as lines, each column as wide as its widest cell: the first two
/// left-aligned, the rest right-aligned.
fn table(out: &mut String, cells: &[Vec<String>]) {
    let width = |c: usize| cells.iter().filter_map(|r| r.get(c)).map(|s| s.chars().count()).max().unwrap_or(0);
    for row in cells {
        let line: Vec<String> = row.iter().enumerate().map(|(c, s)| if c < 2 { format!("{s:<0$}", width(c)) } else { format!("{s:>0$}", width(c)) }).collect();
        writeln!(out, "  {}", line.join("  ").trim_end()).expect("a string");
    }
}

/// What the figures are, a stage in a `host` of its own, its threads
/// pinned to `cores` if any, and the machine's load.
fn legend(o: &Options<'_>, host: &str, cores: &[usize], load: Option<f64>) -> String {
    let mut load = load.map_or(String::new(), |l| format!(" Load {l:.1} when started."));
    if !cores.is_empty() {
        let cores: Vec<String> = cores.iter().map(usize::to_string).collect();
        write!(load, " Thread i pinned to core i of {}.", cores.join(",")).expect("a string");
    }
    if let Some(ns) = o.task_ns {
        write!(load, " Parallel tasks of at least {ns} ns.").expect("a string");
    }
    format!(
        "Deployed search (100-bit). Times: wall, the median of {} run{} after one cold run. Memory: the cold run's peak heap above its own start, a {host} a stage.{load}\n",
        o.reps,
        if o.reps == 1 { "" } else { "s" }
    )
}

/// A workload's records by thread count: a row a thing, its median wall
/// time and its peak a thread count, and its bytes.
fn by_threads(out: &mut String, o: &Options<'_>, records: &[&Record]) {
    let mut head = vec!["stage".to_string(), "what".into()];
    for t in &o.threads {
        head.extend([format!("ms @{t}"), format!("MiB @{t}")]);
    }
    head.push("bytes".into());
    let mut cells = vec![head];
    for r in records.iter().filter(|r| r.threads == o.threads[0]) {
        let mut row = vec![r.stage.name().to_string(), r.what.clone()];
        for &t in &o.threads {
            let at = records.iter().find(|x| x.threads == t && x.stage == r.stage && x.what == r.what);
            row.extend(at.map_or(["-".into(), "-".into()], |x| [ms(x.median.wall), format!("{:.2}", mib(x.peak))]));
        }
        row.push(r.bytes.map_or(String::new(), |b| b.to_string()));
        cells.push(row);
    }
    table(out, &cells);
}

/// A workload's records in full, a line a record.
fn detail(out: &mut String, records: &[&Record]) {
    let head = ["stage", "what", "threads", "cold ms", "min ms", "median ms", "cold cpu", "min cpu", "median cpu", "peak MiB", "kept MiB", "bytes"];
    let mut cells = vec![head.map(String::from).to_vec()];
    for r in records {
        let mut row = vec![r.stage.name().to_string(), r.what.clone(), r.threads.to_string()];
        row.extend([r.cold.wall, r.min.wall, r.median.wall, r.cold.cpu, r.min.cpu, r.median.cpu].map(ms));
        row.extend([format!("{:.2}", mib(r.peak)), format!("{:.2}", mib(r.kept)), r.bytes.map_or(String::new(), |b| b.to_string())]);
        cells.push(row);
    }
    table(out, &cells);
}

/// Each record's phases, the longest first.
fn phases(out: &mut String, records: &[&Record]) {
    for r in records.iter().filter(|r| !r.phases.is_empty()) {
        writeln!(out, "\n  {} {}, {} thread{}, the cold run by phase:", r.stage.name(), r.what, r.threads, if r.threads == 1 { "" } else { "s" })
            .expect("a string");
        let mut by = r.phases.clone();
        by.sort_by(|a, b| b.time.wall.total_cmp(&a.time.wall));
        let mut cells = vec![["phase", "", "ms", "cpu ms", "peak MiB"].map(String::from).to_vec()];
        cells.extend(by.iter().map(|p| vec![p.name.clone(), String::new(), ms(p.time.wall), ms(p.time.cpu), format!("{:.2}", mib(p.peak))]));
        table(out, &cells);
    }
}

/// `s` as a JSON string.
fn quoted(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

/// A time as a JSON object, in seconds.
fn time(t: Time) -> String {
    format!("{{\"wall_s\":{},\"cpu_s\":{}}}", t.wall, t.cpu)
}

/// The records as one JSON object.
fn json(o: &Options<'_>, records: &[Record], cores: &[usize], load: Option<f64>) -> String {
    let record = |r: &Record| {
        let phases: Vec<String> =
            r.phases.iter().map(|p| format!("{{\"name\":{},\"time\":{},\"peak_bytes\":{}}}", quoted(&p.name), time(p.time), p.peak)).collect();
        format!(
            "{{\"workload\":{},\"threads\":{},\"stage\":{},\"what\":{},\"cold\":{},\"min\":{},\"median\":{},\"peak_bytes\":{},\"kept_bytes\":{},\"bytes\":{},\"phases\":[{}]}}",
            quoted(r.workload),
            r.threads,
            quoted(r.stage.name()),
            quoted(&r.what),
            time(r.cold),
            time(r.min),
            time(r.median),
            r.peak,
            r.kept,
            r.bytes.map_or("null".into(), |b| b.to_string()),
            phases.join(",")
        )
    };
    let records: Vec<String> = records.iter().map(record).collect();
    format!(
        "{{\"reps\":{},\"load\":{},\"pin\":{cores:?},\"task_ns\":{},\"records\":[\n{}\n]}}\n",
        o.reps,
        load.map_or("null".into(), |l| l.to_string()),
        o.task_ns.map_or("null".into(), |ns| ns.to_string()),
        records.join(",\n")
    )
}

/// **The report** of `records` as `o` asks, each stage run in a `host`
/// (a process, a worker) of its own, its threads pinned to `cores` if any.
pub(crate) fn write(o: &Options<'_>, records: &[Record], host: &str, cores: &[usize], load: Option<f64>) -> String {
    if o.format == Format::Json {
        return json(o, records, cores, load);
    }
    let mut out = legend(o, host, cores, load);
    for w in &o.workloads {
        let of: Vec<&Record> = records.iter().filter(|r| r.workload == w.name).collect();
        writeln!(out, "\n{}: {}", w.name, w.about).expect("a string");
        match o.format {
            Format::Table => by_threads(&mut out, o, &of),
            Format::Detail => detail(&mut out, &of),
            Format::Json => unreachable!("written above"),
        }
        phases(&mut out, &of);
    }
    out
}
