//! **A proof file's bytes, tampered, through the decider**: the wire sweep
//! of `morps_core::testing::tamper` over the file's map
//! (`morps_pcs::testing::tamper::file_sweep`) — every section of the file
//! (`docs/proof-format.md` §3): the header byte by byte, the stream's
//! elements by segment and kind, the trailer's count, columns and siblings —
//! each kind's first and last cell and seeded others moved, the file cut at
//! seeded lengths and extended. Each mutated file must be refused, and no
//! mutation may panic.

use morps_artifact::file::Header;
use morps_core::testing::tamper::{Coverage, Plan};
use morps_core::wire::Locator;
use morps_decider::{Decider, Expected};
use morps_pcs::testing::tamper::{Judge, file_sweep, schedule_locator};

/// Sweep `bytes` through `decider`, which decides it: `random` more cells
/// of each `(segment, kind)` drawn by `seed`, the stream placed by `loc`
/// (a recording's, with its phase marks) or, with none, by the artifact's
/// schedule (kinds alone). `decider` decides `bytes` itself under `expect`.
/// Prints the table and the time.
///
/// # Panics
///
/// If a mutation is accepted or panics, or a kind of cell is never tried
/// ([`Coverage::assert_sound`]).
pub fn sweep(title: &str, decider: &Decider, bytes: &[u8], expect: Expected<'_>, loc: Option<&Locator>, random: usize, seed: u64) -> Coverage {
    let t0 = std::time::Instant::now();
    let key = Header::artifact_of(bytes).expect("the file names its artifact");
    let plan = Plan::Sample { random, seed };
    let decide = |b: &[u8]| decider.decide(b, expect).map(drop);
    // The file's shape is its tape's: a clear level's columns carry no salt
    // to sweep.
    let shape = decider.admitted(&key).expect("the artifact is admitted").content().file_shape().expect("the file's shape");
    let cov = file_sweep(title, bytes, &shape, loc.unwrap_or(&schedule_locator(&shape)), plan, Judge::Verifier, decide);
    cov.assert_sound();
    eprintln!("{title}: {} tampered files refused in {:.1} s", cov.tried(), t0.elapsed().as_secs_f64());
    cov
}
