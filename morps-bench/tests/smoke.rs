//! **The bench runs**: every stage of `S` at one thread and at two through
//! the binary, each record with its times, its peak and its phases, and a
//! bad command line refused; and the page's path, natively.
//!
//! ```text
//! cargo test --profile check-release -p morps-bench --test smoke
//! ```

use std::process::Command;

fn bench(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_morps-bench")).args(args).output().expect("the bench runs")
}

#[test]
fn every_stage_of_s_is_measured() {
    let out = bench(&["s", "--stage", "keygen,setup,check,prove,decide", "--threads", "1,2", "--reps", "1", "--phases", "--format", "json"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let json = String::from_utf8(out.stdout).expect("text");
    let records: Vec<&str> = json.lines().filter(|l| l.starts_with("{\"workload\":\"s\"")).collect();
    // A thread count: keygen, two setups, and two cases checked, proved and decided.
    assert_eq!(records.len(), 2 * (1 + 2 + 3 * 2), "{json}");
    for stage in ["keygen", "setup", "check", "prove", "decide"] {
        for threads in [1, 2] {
            let of = |r: &&&str| r.contains(&format!("\"threads\":{threads},\"stage\":\"{stage}\""));
            assert!(records.iter().filter(of).count() >= 1, "{stage} at {threads}");
        }
    }
    assert!(records.iter().all(|r| !r.contains("\"peak_bytes\":0,")), "every cold run has a peak");
    let proved = records.iter().filter(|r| r.contains("\"stage\":\"prove\""));
    assert!(proved.clone().all(|r| r.contains("\"name\":\"pcs.commit.encode\"")), "a proof's phases are the prover's marks");
    assert!(proved.clone().all(|r| !r.contains("\"bytes\":null")), "a proof's bytes");

    let table = bench(&["s", "--stage", "decide", "--threads", "1", "--reps", "1"]);
    let table = String::from_utf8(table.stdout).expect("text");
    assert!(table.contains("decide  first (S)") && table.contains("ms @1"), "{table}");
}

#[test]
fn a_bad_command_line_is_refused() {
    for args in [&["nope"][..], &["--threads", "0"], &["--stage", "proof"], &["--reps"], &["--task-ns", "0"], &["--pin", "fast"]] {
        let out = bench(args);
        assert!(!out.status.success() && String::from_utf8_lossy(&out.stderr).contains("usage:"), "{args:?}");
    }
}

/// The browser page's path (`morps_bench::page`), natively: the command
/// line's cells, one measured over its directory's bytes, and its report.
#[test]
fn the_page_measures_a_cell_and_reports_it() {
    use morps_bench::page;
    let workloads = &morps_bench::generic::WORKLOADS;
    let args = ["s", "--stage", "decide", "--threads", "1", "--reps", "1"].map(String::from);
    let cells = page::cells(workloads, &args, 4).expect("the cells");
    assert_eq!(cells, "s\t1\tdecide\t1\tplain\t-\t-\n");
    let s = workloads.iter().find(|w| w.name == "s").expect("S");
    let keys = ((s.plan)().family)().keygen().expect("keygen").encode();
    let out = page::cell(workloads, cells.trim_end(), &keys).expect("a cell");
    let report = page::report(workloads, &args, 4, &format!("{out}END\n")).expect("the report");
    assert!(report.contains("decide  first (S)") && report.contains("a worker a stage"), "{report}");
    assert!(page::cells(workloads, &["nope".into()], 4).unwrap_err().contains("usage:"));
    assert!(page::cell(workloads, "s\t1\tnope\t1\tplain\t-\t-", &keys).is_err());
    assert!(page::cells(workloads, &["--pin".into(), "fastest".into()], 4).unwrap_err().contains("--pin"), "a page pins nothing");
}
