//! **What keygen and the setups cost** (`docs/setup-phase.md` §3.5):
//! CPU ms of `finder::keygen` at `K`, then of `ProverSetup::new`,
//! `ProverSetup::checked`, `records` and `VerifierSetup::new` over its key,
//! each a median of its calls (`REPS` keygens, three times as many setups).
//! Run one thread (`RAYON_NUM_THREADS=1`), two builds interleaved:
//!
//!   cargo run --release -p morps-snark --example keygen_time 2 3
use morps_artifact::mode::Pads;
use morps_core::testing::meter::cpu_secs;
use morps_snark::recursion::{
    cache, finder,
    setup::{ProverSetup, VerifierSetup},
};

fn med(mut v: Vec<f64>) -> String {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    format!("median {:.1} min {:.1} max {:.1} (n={})", v[v.len() / 2], v[0], v[v.len() - 1], v.len())
}

fn cpu<T>(f: impl FnOnce() -> T) -> (T, f64) {
    let c = cpu_secs();
    let t = f();
    (t, (cpu_secs() - c) * 1e3)
}

fn run<const K: usize>(reps: usize) {
    let label = b"keygen-count".to_vec();
    let declared = finder::Declared::deployed::<K, Pads>(Default::default()).unwrap();
    let mut ks = Vec::new();
    let mut key = None;
    for _ in 0..reps {
        let (k, ms) = cpu(|| finder::keygen::<K, Pads>(&label, Default::default(), &declared).expect("keygen"));
        ks.push(ms);
        key = Some(k);
    }
    let key = key.unwrap();
    let files = cache::kept(&key);
    let (mut p, mut c, mut r, mut v) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for _ in 0..reps * 3 {
        p.push(cpu(|| drop(ProverSetup::<K>::from_key(&key, &label).expect("setup"))).1);
        let (s, ms) = cpu(|| ProverSetup::<K>::checked(&key.art.bytes, &files, &label).expect("checked"));
        c.push(ms);
        r.push(cpu(|| s.records().expect("records")).1);
        v.push(cpu(|| drop(VerifierSetup::<K>::from_key(&key, &label).expect("vsetup"))).1);
    }
    println!("K={K} keygen {}", med(ks));
    println!("K={K} ProverSetup::new {}", med(p));
    println!("K={K} ProverSetup::checked {}", med(c));
    println!("K={K} records {}", med(r));
    println!("K={K} VerifierSetup::new {}", med(v));
}

fn main() {
    let k: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(2);
    let reps = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(3);
    if k == 1 { run::<1>(reps) } else { run::<2>(reps) }
}
