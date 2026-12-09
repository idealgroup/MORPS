//! Measure the decider over an on-disk entry: `decide_dir <dir> [reps]`.
//! Times the store's index, the artifacts' admission and each proof's
//! decision, and reports the heap's peak in each.

#![allow(clippy::disallowed_methods, reason = "a test/example/bench crate: the truncating zip is allowed (clippy.toml)")]

use std::time::Instant;

use morps_artifact::file::{Header, ProofFile};
use morps_cart::store::MatrixStore;
use morps_core::testing::meter::{self, mib};
use morps_core::transcript::Keyed;
use morps_decider::{Admitted, Decider};

#[global_allocator]
static ALLOC: meter::Counting = meter::Counting;

fn phase<T>(name: &str, f: impl FnOnce() -> T) -> T {
    let base = meter::start_run();
    let t = Instant::now();
    let r = f();
    let ms = t.elapsed().as_secs_f64() * 1e3;
    eprintln!("{name:<28} {ms:9.2} ms   live {:7.2} MiB   peak +{:7.2} MiB", mib(meter::live()), mib(meter::run_peak() - base));
    r
}

fn main() {
    let mut args = std::env::args().skip(1);
    let dir = std::path::PathBuf::from(args.next().expect("a directory"));
    let reps: usize = args.next().map_or(1, |s| s.parse().expect("reps"));
    let files = phase("Dir::read", || morps_decider::Dir::read(&dir).expect("the directory reads"));
    let mut files = files;
    let store = phase("MatrixStore::from_files", || MatrixStore::from_files(std::mem::take(&mut files.carts)).expect("store"));
    let mut decider = Decider::new(store, morps_snark::recursion::leaf_table());
    let keys = phase("admit_dir", || decider.admit_dir(&files).expect("admit"));
    if let Ok(n) = std::env::var("ADMIT_REPS") {
        let arts: Vec<_> = morps_cart::list_dir(&dir).unwrap().into_iter().filter(|p| p.extension().is_some_and(|x| x == "morpsa")).collect();
        let bytes = std::fs::read(&arts[0]).unwrap();
        for _ in 0..n.parse::<usize>().unwrap() {
            phase("  Admitted::admit", || Admitted::admit(morps_core::artifact::Hashed::of(&bytes)).unwrap());
        }
        return;
    }
    eprintln!("{} famil(ies), {} matrices", keys.len(), decider.store().len());
    let proofs: Vec<_> =
        morps_cart::list_dir(&dir).unwrap().into_iter().filter(|p| p.extension().is_some_and(|x| x == morps_artifact::file::PROOF_EXT)).collect();
    for p in &proofs {
        let bytes = std::fs::read(p).unwrap();
        eprintln!("-- {} ({} bytes)", p.file_name().unwrap().to_string_lossy(), bytes.len());
        for _ in 0..reps {
            let key = Header::artifact_of(&bytes).unwrap();
            let shape = phase("  file_shape", || decider.admitted(&key).unwrap().content().file_shape().unwrap());
            let (header, file) = phase("  ProofFile::parse", || ProofFile::parse(&bytes, &shape).unwrap());
            phase("  run_level", || decider.run_proof(&key, Keyed::new(&header.label, &header.public), &file).unwrap());
            // Any file in the directory: its own label, at any state.
            let state = if header.public.len() == 32 { morps_decider::State::KeyOnly } else { morps_decider::State::Any };
            phase("  decide (whole)", || {
                decider.decide(&bytes, morps_decider::Expected { label: &header.label, params: &[], state, role: morps_decider::RoleId(0) }).unwrap()
            });
            let security = decider.admitted(&key).unwrap().security().map_or_else(|e| e.to_string(), |s| s.to_string());
            eprintln!("  accepts; {security}");
        }
    }
}
