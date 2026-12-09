//! **`morps-bench`**: the workloads without an application
//! ([`morps_bench::generic`]) under the harness ([`morps_bench::main`]).
//!
//! ```text
//! cargo run --release -p morps-bench -- s2 --threads 1,4 --stage prove,decide
//! ```

fn main() -> std::process::ExitCode {
    morps_bench::main(&morps_bench::generic::WORKLOADS)
}
