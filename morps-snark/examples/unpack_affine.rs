//! **The unpack matrix `G` as `Affine::Pair` nodes, against its run list**
//! — a measurement, read by nothing in the prover or the verifier.
//!
//! `G` (`keccak.x_gather`, `docs/hash-layout.md` §8) is written as a
//! balanced `Sum` of one `Affine::Pair` node per piece under the `z`
//! replication ([`morps_iop::keccak::dense::dense_gather_artifact_in`]). Here the
//! level's file at the fixed points `S` and `S₂` is set against the same
//! matrix written as a `RunList` of its lowered runs, and this
//!
//! * checks the two files are one matrix: every stored entry, and the MLE at
//!   random and structured points four ways (the run list's `mle_at`, the
//!   Affine file's `mle_at`, its owned [`morps_cart::AffineMle`], and
//!   `morps_decider::matrix_mle`), and the three operations the prover's
//!   fold calls (`apply`, `apply_transpose`, `apply_transpose_factored` at an
//!   eq point) exactly on real-size vectors;
//! * writes `G` at `S` and `S₂` for the Python reader
//!   (`python/fixtures/affine/g_S.cart`, `g_S2.cart`, `expected_g.tsv`);
//! * prints sizes, the single-thread best-of-n times of the MLE and of those
//!   three operations with each one's heap peak, and the one-time costs a
//!   freshly resolved matrix pays: the lowering, and reading the nodes.
//!
//! An example, for its counting global allocator. Run with
//!
//! ```text
//! cargo run --release -p morps-snark --example unpack_affine
//! ```

#![allow(clippy::disallowed_methods, reason = "a test/example/bench crate: the truncating zip is allowed (clippy.toml)")]

use morps_artifact::mode::Pads;
use std::time::Instant;

use morps_cart::{AlignedBytes, Artifact, Builder, Factored, Matrix, Repl};
use morps_core::F128;
use morps_core::testing::SplitMix;
use morps_core::testing::meter;
use morps_field::hex::element as hex;
use morps_iop::keccak::cart::X_GATHER;
use morps_snark::recursion::cache;
use morps_snark::recursion::setup::ProverSetup;

#[global_allocator]
static ALLOC: meter::Counting = meter::Counting;

/// The fixed-point chain's label (`tests/fixed_point.rs`).
const LABEL: &[u8] = b"morps-chain";

/// `m` as a `RunList` of its lowered runs, on its spaces and replication.
fn runlist_file(m: &Matrix<'_>, nu: u32) -> Vec<u8> {
    let runs: Vec<(u32, u32, u32)> = m.runs().expect("lowers").iter().map(|r| (r.row0 as u32, r.n as u32, r.col0 as u32)).collect();
    let lane_vars = m.num_cols().trailing_zeros() - 6;
    let mut bld = Builder::new();
    let rows = bld.space("padded", &[("z", 6), ("lane", 6), ("instance", nu)]).unwrap();
    let cols = bld.space("box", &[("z", 6), ("lane", lane_vars)]).unwrap();
    let body = bld.run_list(&runs);
    bld.matrix(X_GATHER, rows, cols, &[Repl { row_block: 0, col_block: 0 }], body).unwrap();
    bld.build()
}

/// Every stored local entry, sorted.
fn entries(m: &Matrix<'_>) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    m.walk_local(|i, j, v| {
        assert_eq!(v, F128::ONE, "a 0/1 matrix");
        out.push((i, j));
    })
    .unwrap();
    out.sort_unstable();
    out
}

/// Best wall and CPU seconds of `n` runs of `f`, and the heap peak above
/// the live bytes before the first.
fn time<T>(n: usize, mut f: impl FnMut() -> T) -> (f64, f64, usize) {
    let (mut wall, mut cpu) = (f64::MAX, f64::MAX);
    let base = meter::start_run();
    for _ in 0..n {
        let (t, c) = (Instant::now(), meter::cpu_secs());
        std::hint::black_box(f());
        wall = wall.min(t.elapsed().as_secs_f64());
        cpu = cpu.min(meter::cpu_secs() - c);
    }
    (wall, cpu, meter::run_peak() - base)
}

/// `(major, minor)` from the header.
fn version(bytes: &[u8]) -> (u16, u16) {
    (u16::from_le_bytes([bytes[20], bytes[21]]), u16::from_le_bytes([bytes[22], bytes[23]]))
}

fn ms(s: f64) -> String {
    format!("{:.3}", s * 1e3)
}

/// One shape's check and measurement over the level's file `new_bytes`;
/// `G`'s lines for `expected_g.tsv` (`emit_affine_fixtures`' format: the
/// content hash and entries, and the MLE at two points through the run
/// list, not the Affine nodes' walks).
fn measure(name: &str, nu: u32, new_bytes: &[u8], pool: &rayon::ThreadPool) -> Vec<String> {
    let new_al = AlignedBytes::from_slice(new_bytes);
    let new_a = Artifact::parse(&new_al).unwrap();
    let new = new_a.matrix_named(X_GATHER).unwrap();
    let old_bytes = runlist_file(&new, nu);
    let old_al = AlignedBytes::from_slice(&old_bytes);
    let old_a = Artifact::parse(&old_al).unwrap();
    let old = old_a.matrix_named(X_GATHER).unwrap();
    let owned = new.affine_mle().expect("an all-Affine body");
    let (nr, nc) = (old.num_rows().trailing_zeros() as usize, old.num_cols().trailing_zeros() as usize);

    let eo = entries(&old);
    assert_eq!(entries(&new), eo, "{name}: the Affine file's entries are the run list's");
    let mut rng = SplitMix(0xAFF1 ^ nr as u64);
    for _ in 0..64 {
        let (i, j) = (rng.word() % old.num_rows(), rng.word() % old.num_cols());
        assert_eq!(new.entry(i, j), old.entry(i, j), "{name}: entry ({i}, {j})");
    }
    let structured = |rng: &mut SplitMix, n: usize, k: u64| -> Vec<F128> {
        rng.point(n)
            .into_iter()
            .enumerate()
            .map(|(i, v)| match k {
                1 if i % 2 == 0 => F128::ZERO,
                2 if i % 3 == 0 => F128::ONE,
                _ => v,
            })
            .collect()
    };
    for k in 0..3u64 {
        for _ in 0..4 {
            let (x, y) = (structured(&mut rng, nr, k), structured(&mut rng, nc, k));
            let want = old.mle_at(&x, &y).unwrap();
            assert_eq!(new.mle_at(&x, &y).unwrap(), want, "{name}: the Affine file's mle_at");
            assert_eq!(owned.mle(&x, &y), want, "{name}: AffineMle");
            assert_eq!(morps_decider::matrix_mle(&new, &x, &y).unwrap(), want, "{name}: the decider");
        }
    }
    let (vc, vr) = (rng.point(1 << nc), rng.point(1 << nr));
    assert_eq!(new.apply(&vc).unwrap(), old.apply(&vc).unwrap(), "{name}: apply");
    assert_eq!(new.apply_transpose(&vr).unwrap(), old.apply_transpose(&vr).unwrap(), "{name}: apply_transpose");
    let f = Factored::eq(&rng.point(nr), &[6, 6, nu]);
    assert_eq!(new.apply_transpose_factored(&f).unwrap().to_dense(), old.apply_transpose_factored(&f).unwrap().to_dense(), "{name}: the factored transpose");

    println!("\n=== {name}: nu_rows {nr}, nu_cols {nc}, local entries {}", eo.len());
    println!("run list: {} runs, file {} B, CART v{:?}", old.runs().unwrap().len(), old_bytes.len(), version(&old_bytes));
    println!("Affine:   {} Affine::Pair nodes, file {} B, CART v{:?}", owned.nodes().len(), new_bytes.len(), version(new_bytes));
    pool.install(|| {
        let (x, y) = (rng.point(nr), rng.point(nc));
        let rows = [
            ("mle", time(9, || old.mle_at(&x, &y).unwrap()), time(9, || owned.mle(&x, &y))),
            ("apply", time(9, || old.apply(&vc).unwrap()), time(9, || new.apply(&vc).unwrap())),
            ("apply_transpose", time(9, || old.apply_transpose(&vr).unwrap()), time(9, || new.apply_transpose(&vr).unwrap())),
            ("transpose_factored", time(9, || old.apply_transpose_factored(&f).unwrap()), time(9, || new.apply_transpose_factored(&f).unwrap())),
        ];
        println!(
            "{:<20} {:>11} {:>11} {:>10} | {:>11} {:>11} {:>10}",
            "op (1 thread)", "runs wall ms", "runs cpu ms", "runs peak", "aff wall ms", "aff cpu ms", "aff peak"
        );
        for (op, o, n) in rows {
            println!("{:<20} {:>11} {:>11} {:>8.2}Mi | {:>11} {:>11} {:>8.2}Mi", op, ms(o.0), ms(o.1), meter::mib(o.2), ms(n.0), ms(n.1), meter::mib(n.2));
        }
        // The one-time costs of a freshly resolved matrix.
        let resolve = time(9, || new_a.matrix_named(X_GATHER).unwrap().num_rows());
        let lower = time(9, || new_a.matrix_named(X_GATHER).unwrap().runs().map(|r| r.len()));
        let nodes = time(9, || new_a.matrix_named(X_GATHER).unwrap().affine_mle().map(|m| m.nodes().len()));
        for (what, t) in [("resolve", resolve), ("resolve + lower", lower), ("resolve + nodes", nodes)] {
            println!("{what:<20} {:>11} {:>11} {:>8.2}Mi", ms(t.0), ms(t.1), meter::mib(t.2));
        }
    });

    let file = format!("g_{name}.cart");
    let h = morps_field::hex::encode(&new.content_hash());
    let es: Vec<String> = eo.iter().map(|(i, j)| format!("{i}:{j}")).collect();
    let mut lines = vec![format!("ok\t{file}\t{X_GATHER}\t{h}\t{}", es.join(","))];
    let mut rng = SplitMix(0x65);
    for _ in 0..2 {
        let (x, y) = (rng.point(nr), rng.point(nc));
        let hexes = |v: &[F128]| v.iter().map(|&a| hex(a)).collect::<Vec<_>>().join(",");
        lines.push(format!("mle\t{file}\t{X_GATHER}\t{}\t{}\t{}", hexes(&x), hexes(&y), hex(old.mle_at(&x, &y).unwrap())));
    }
    lines
}

fn main() {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    println!("uptime: {}", String::from_utf8_lossy(&std::process::Command::new("uptime").output().unwrap().stdout).trim());
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../python/fixtures/affine");
    std::fs::create_dir_all(dir).unwrap();
    let mut lines = Vec::new();
    for (name, unpack) in [
        ("S", ProverSetup::<1>::from_key(&cache::keygen::<1, Pads>(LABEL, Default::default()).0, LABEL).expect("S's setup").case().unpack.clone()),
        ("S2", ProverSetup::<2>::from_key(&cache::keygen::<2, Pads>(LABEL, Default::default()).0, LABEL).expect("S₂'s setup").case().unpack.clone()),
    ] {
        lines.extend(measure(name, unpack.dense.nu as u32, unpack.file.bytes(), &pool));
        std::fs::write(format!("{dir}/g_{name}.cart"), unpack.file.bytes()).unwrap();
    }
    lines.push(String::new());
    std::fs::write(format!("{dir}/expected_g.tsv"), lines.join("\n")).unwrap();
}
