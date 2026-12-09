//! **Where a deployed proof's memory goes**, phase by phase.
//!
//! One deployed Keccak proof (`morps_snark::recursion::proof`) at the deployed
//! workload — a real hiding child's opening
//! (`morps_snark::recursion::fixtures::deployed_workload`): 1,154 real permutations on a
//! 2^11 padded axis (200 path nodes, 50 salted leaves of four blocks and
//! the child's 754-block transcript, whose 64 blocks after the key are
//! its cap, every hash holding what the child computed), `Hiding`, the
//! dense layout committed (`docs/hash-layout.md` §8), the query check,
//! the path steering and the SC consumer as the statement's consumers
//! (`lower::lower`) — run
//! under a counting global allocator, with
//! the phases named by [`morps_core::probe`] marks in
//! `morps_snark::prove`, `morps_snark::recursion::proof::prove_proof`,
//! the statement (`morps_snark::recursion::selector`) and its pipeline (`region::pipeline`).
//!
//! For each phase the table gives the high-water mark of *live* heap
//! bytes reached inside it, the live bytes still outstanding when it
//! ended, the difference between that and the previous phase's end
//! (what the phase kept), and its wall time. A phase's peak counts
//! everything alive at that instant, not only what the phase itself
//! allocated, so the peak column is a running picture of the process
//! and the "kept" column is the phase's own contribution to it. The
//! prover's CPU time (user plus system) is printed beside the total: on
//! a shared machine it is the number to compare, since wall time moves
//! with the load.
//!
//! The statement's chain steps its 24 layer tables backward by the
//! inverse rounds (`morps_iop::keccak::chain::Stepped`), the own groups' rows
//! inside each layer's trit phase (so under `stmt.chi.trit`) and the
//! templates under `stmt.step.inverse`. Each run ends in one
//! `RESULT` line — the run's peak, the statement's table phase, the
//! chain's time split into its layers and its stepping, and the prover's
//! CPU and wall — for a script to collect.
//!
//! `chain NU` instead proves the bare chain (no level, no region half)
//! over `2^NU` random inputs, its tables stepped as the level steps them:
//! the one workload knob that scales the permutation count cheaply, past
//! the deployed `2^11`.
//!
//! `fixed K` instead proves a proof of `S` at `K = 1`, `S₂` at `K = 2`
//! (`docs/recursion.md` §9, §10) — the proof `tests/fixed_point.rs`
//! meters: the artifact from keygen's cache, `K` distinct first proofs
//! under `S`'s key, and the proof over them (at depth 1),
//! its prover alone under the phase table. Its table is coarse — the
//! consecutive marks of one group merged ([`coarse`]), in MiB above the
//! prover's start — and `MEM_PHASES_ALL=1` adds the mark-by-mark one;
//! `MEM_PHASES_COPIES=1` takes `K` copies of one first proof instead, whose
//! owed claims share their points.
//!
//! `level K [REPS]` (the prover audit) instead runs one whole
//! proof of the fixed point end to end through `S`'s setup, as the chain
//! does (`ProverSetup::prove`) — the workload, the case, the level's
//! parts, the prove, and the fill — timed by the fixture's
//! `h.*` marks beside the prover's coarse table, on one rayon pool so a
//! sampler sees one stack. `LEVEL_SAMPLE=SECS` attaches macOS `sample`
//! to the process from the first proof on (`LEVEL_SAMPLE_OUT` the file),
//! `MEM_PHASES_ALL=1` prints every mark, and `LEVEL_DEPTH=D` runs the
//! chain on to depth `D` instead, printing the phases that read the
//! children's files. Each rep's `RESULT` line carries the prove's own
//! wall and CPU beside the whole proof's, and after the reps one more
//! proof's native verifier is timed, the best of five, at the shape its artifact
//! records, beside the derivation it does not run (`VERIFY`,
//! `docs/verifier-artifact-format.md` §12).
//!
//! `loop REPS` instead proves the deployed proof `REPS` times over
//! one case, after one warm-up, for its parallel scaling: the median and
//! mean wall and CPU a proof, every proof's stream checked equal to the
//! first's, and the phases' wall and CPU a proof averaged over the reps
//! (`MEM_PHASES_ALL=1` every phase); its `LOOP` line is for a script.
//! `fixed K` takes the same repetitions of its proof with
//! `MEM_PHASES_REPS=N`.
//!
//! `cold emit K APP DIR` writes `S`'s key directory and `K` first proofs'
//! files to `DIR` (`APP` is `none`, `counter` at `K = 1` or `merge` at
//! `K = 2`); `cold run K APP DIR`, in a fresh process, is the cold start
//! end to end: the files read, the setup built from them, the proof made
//! over the children's files and written, each stage's absolute live-heap
//! peak beside its time, then the setup's marks and the prover's phases
//! (`COLD_SETUP_REPS`, `COLD_PROVE_REPS` repeat a stage for a sampler).
//!
//! `score K APP DIR [REPS]` is **the scoreboard** every change is measured
//! with ([`score`]): keygen fresh, the key directory's bytes by role, the
//! library's lines, then a fresh process for the setup and the proof, cold
//! and warm, split by their marks. One `SCORE K APP METRIC COLD WARM UNIT`
//! line a metric; `indep.*` lines are a proof's work outside its prover
//! that reads no child's proof.
//!
//! Every mode runs on a thread of one rayon pool ([`main`]);
//! `MEM_PHASES_NOINSTALL=1` runs it on the main thread instead.
//!
//! Measurement only: no mark changes a transcript, a wire or a claim.
//!
//!   cargo run --release -p morps-snark --example mem_phases
//!   cargo run --release -p morps-snark --example mem_phases chain 13
//!   RAYON_NUM_THREADS=1 cargo run --release -p morps-snark --example mem_phases fixed 2
//!   RAYON_NUM_THREADS=1 cargo run --release -p morps-snark --example mem_phases level 2 4
//!   MEM_PHASES_NOCOUNT=1 RAYON_NUM_THREADS=10 cargo run --release -p morps-snark --example mem_phases loop 30
//!   cargo run --release -p morps-snark --example mem_phases cold emit 2 none /tmp/cold
//!   RAYON_NUM_THREADS=1 cargo run --release -p morps-snark --example mem_phases cold run 2 none /tmp/cold

#![allow(clippy::disallowed_methods, reason = "a test/example/bench crate: the truncating zip is allowed (clippy.toml)")]

use morps_artifact::mode::Pads;
use std::time::Instant;

use morps_core::F128;
use morps_core::channel::Prover;
use morps_core::cs::Pcs as _;
use morps_core::sym::Plain;
use morps_core::testing::SplitMix;
use morps_core::testing::meter::{self, Row, cpu_secs, mib, peak_rss, take_rows};
use morps_core::transcript::Keyed;
use morps_iop::keccak::dense::DenseFold;
use morps_snark::recursion::fixtures::{deployed_case, deployed_workload};
use morps_snark::recursion::proof::{ProofWitness, prove_proof};
use morps_snark::recursion::setup::{ProofParts, with_proof_parts};

#[global_allocator]
static ALLOC: meter::Counting = meter::Counting;

/// The deployed proof's prover seed. The query grind's cost is the winning
/// nonce, a geometric draw with mean `2^bits` that the seed fixes. This
/// seed's nonce is near that mean: 1.04M attempts, against
/// `2^20 ≈ 1.05M`. So the
/// prover's total reads as a typical proof's, not a lucky or unlucky one.
const DEPLOYED_SEED: u64 = 35;

// ------------------------------------------------------------------ run

/// **What is live before the proof**, by what holds it: the live-byte
/// difference across each construction, and a deep size of each large
/// structure of the SC consumer's, measured by cloning it under the
/// counting allocator (the clone's allocations are exactly its heap).
struct Resident(Vec<(String, usize)>);

impl Resident {
    fn step(&mut self, what: &str, since: &mut usize) {
        let now = meter::live();
        self.0.push((what.to_string(), now.wrapping_sub(*since)));
        *since = now;
    }
}

/// The heap a clone of `x` allocates: its deep size.
fn deep<T: Clone>(x: &T) -> usize {
    let before = meter::live();
    let y = x.clone();
    let after = meter::live();
    drop(y);
    after.wrapping_sub(before)
}

fn run(w: &morps_snark::recursion::case::DeployedWorkload, workload: usize) {
    let mut res = Resident(vec![("the workload (deployed_workload), shared by every run".into(), workload)]);
    let mut since = meter::live();
    let c = deployed_case(w);
    res.step("the case at the deployed shape (deployed_case)", &mut since);
    with_proof_parts(w, &c, |pt| {
        res.step("the proof's declaration (with_level_parts): the fold object, the lifts, the statement", &mut since);
        run_over(pt, res)
    });
}

/// [`run`] over the level's declaration.
fn run_over(pt: &ProofParts<'_>, res: Resident) {
    let (w, c, d, fold) = (pt.w, pt.c, &pt.d, pt.fold);
    let grid = c.pcs.grid();
    let wit = ProofWitness {
        inputs: &c.inputs,
        dense: &c.dense,
        aux: &c.aux,
        sc: &[morps_snark::recursion::consumer::ScWitness { widths: &w.children[0].plan.widths, z: w.children[0].z() }],
    };
    let lay = &c.case.lowered.hashes.lay;
    let real: usize = lay.classes.iter().map(|k| k.real * k.blocks).sum();

    let (nu_r, nu_c) = c.case.cfg.dims;
    let e = std::mem::size_of::<F128>();
    println!();
    println!("=== deployed ===");
    println!("  workload      {} real permutations, {} instances on a 2^{} padded axis", real, lay.instances, lay.nu);
    println!(
        "  committed     D = {} bits ({} real x 2,048 = {} before the dense layout); \
         the region commits {} bits",
        c.case.unpack.dense.n_bits(),
        c.case.unpack.dense.instances(),
        c.case.unpack.dense.instances() * 2048,
        grid.committed * grid.wit_cols() * 128
    );
    let shape = &c.case.pcs;
    println!(
        "  shape         {} rows, domain 2^{}, {} queries; rate {}/{}",
        c.pcs.layout().n_rows,
        shape.log_domain,
        shape.n_queries,
        c.pcs.layout().msg_len(),
        c.pcs.layout().codeword_len(),
    );
    println!("  level dims    (nu_r, nu_c) = ({nu_r}, {nu_c})");
    println!(
        "  grid          p_rows {} (box; {} committed) x 2^{} columns, l_rows {}, packed cells {} ({:.1} MiB as F128)",
        grid.p_rows,
        grid.committed,
        grid.log_wit_cols,
        grid.l_rows,
        grid.packed_len(),
        mib(grid.packed_len() * e)
    );
    println!(
        "  witness cube  2^{} = {} field bits: {:.1} MiB packed, which is what the level holds\n\
         \x20               ({:.1} MiB as F128 on the dense path, which this proof does not take)",
        nu_c,
        1usize << nu_c,
        mib((1usize << nu_c) / 8),
        mib((1usize << nu_c) * e)
    );
    println!(
        "  rider tables  row half 2^{} = {:.1} MiB, column half 2^{} = {:.1} MiB, and an eq table\n\
         \x20               of the same size beside each -- what a DENSE rider would cost. The\n\
         \x20               unpack matrix has a closed form (its Affine nodes), so the riders hold none of it",
        nu_r,
        mib((1usize << nu_r) * e),
        nu_c,
        mib((1usize << nu_c) * e)
    );
    println!("  matrix file   {:.1} MiB ({} bytes)", mib(c.case.unpack.file.bytes().len()), c.case.unpack.file.bytes().len());
    let per: Vec<usize> = c.case.lowered.steps.iter().map(|k| k.tiles(&c.case.lowered.hashes.groups[0].reads).len()).collect();
    println!(
        "  statement     {} tile claims by {} consumers ({per:?} tiles each), {} deferred vectors",
        per.iter().sum::<usize>(),
        per.len(),
        c.case.lowered.fixed.len()
    );

    // Where the live bytes the proof starts over come from.
    let sc = c.sc();
    let plan = &w.children[0].plan;
    println!();
    println!("  resident before the proof, by construction (MiB):");
    for (what, b) in &res.0 {
        println!("    {:>7.2}  {what}", mib(*b));
    }
    println!("  deep sizes (MiB, a clone's heap):");
    let sized: [(&str, usize); 16] = [
        ("w.children[0].files.file: the child's deferred vectors", deep(&w.children[0].files.file)),
        ("w.children[0].files.unpack: the child's unpack matrix file", deep(&w.children[0].files.unpack.file.bytes())),
        ("w.absorbed: every hash's absorbed blocks", deep(&w.absorbed)),
        ("c.case.lowered.hashes: HashLayout", deep(&c.case.lowered.hashes)),
        ("c.case.unpack.dense: DenseLayout", deep(&c.case.unpack.dense)),
        ("c.case.lowered.fixed: deferred vectors", deep(&c.case.lowered.fixed)),
        ("c.inputs: padded permutation inputs", deep(&c.inputs)),
        ("c.dense: dense permutation inputs", deep(&c.dense)),
        ("c.aux: Aux cells (a copy of the child's)", deep(&c.aux)),
        ("child.plan: Plan (layout, calls, points, counts)", deep(&**plan)),
        ("child.z: the verifier's witness", deep(&w.children[0].z().to_vec())),
        ("child.middle: its level.system", deep(&*w.children[0].middle)),
        ("child.proof + schedule (the child level)", deep(&w.children[0].schedule.to_vec())),
        ("sc.mats.views: V (row- and cell-major)", deep(&sc.mats.views)),
        ("sc.mats.rest: R (row- and cell-major)", deep(&sc.mats.rest)),
        ("c.case.unpack.bytes: the unpack matrix file", deep(&c.case.unpack.file.bytes())),
    ];
    for (what, b) in sized {
        println!("    {:>7.2}  {what}", mib(b));
    }
    println!(
        "  SC shape: nu_view {} (V rows 2^{}), V cells 2^{}, R elems 2^{}; nnz V {}, R {}, level.system {}; \
         cells {} ({} ties), virtual rows {}, constrained rows {}; z {} cells",
        sc.sc.shape.nu,
        sc.mats.views.nu_view + 2,
        sc.mats.views.nu_cells,
        sc.mats.rest.nu_cells,
        sc.mats.views.nnz(),
        sc.mats.rest.nnz(),
        sc.mats.middle.nonzeros().iter().sum::<usize>(),
        plan.widths.aux,
        plan.rows.ties,
        plan.rows.vrows,
        plan.rows.constrained,
        w.children[0].z().len(),
    );
    {
        let powers = |m: &morps_snark::wiring::padded::Views| m.entries().map(|(_, c, _)| c % 128).collect::<std::collections::BTreeSet<_>>().len();
        let named = |m: &morps_snark::wiring::padded::Views| m.entries().filter(|e| e.1 % 128 != 0).count();
        println!(
            "  SC Frobenius: V reads {} distinct powers, R {}; {} of {} entries name a power",
            powers(&sc.mats.views),
            powers(&sc.mats.rest),
            named(&sc.mats.views) + named(&sc.mats.rest),
            sc.mats.views.nnz() + sc.mats.rest.nnz()
        );
    }

    // Keyed as the child was: the SC consumer checks the child absorbed
    // its parent's key (`docs/recursion.md` §7.2).
    let mut p = Prover::keyed(Keyed::new(b"morps-deployed", &w.public()), Plain);
    // The level's shape, once a shape (`morps_snark::CompiledShape`: the
    // source tape compiled): not the proof's.
    let shape = d.derived::<Pads>(&c.pcs).map(|d| d.shape).expect("the level lays out");
    // Building the workload proves and records a child level, and the
    // slot census, the shape and the tape walk the statement: their marks
    // are not the proof's.
    drop(take_rows());
    let base = meter::start_run();
    let (t0, c0) = (Instant::now(), cpu_secs());
    let (_acc, _file) =
        prove_proof::<Pads>(&c.pcs, d, &shape, fold, &wit, morps_hash::prg::ProverSeed::pinned(DEPLOYED_SEED), &mut p).expect("the deployed proof proves");
    let total = t0.elapsed().as_secs_f64();
    let cpu = cpu_secs() - c0;
    let rows = take_rows();
    report(&rows, base, total, cpu, real, "deployed");
    micro(c, &morps_snark::recursion::proof::ScBits::of(c.case.lowered.step().expect("the System step")), fold);
}

/// The phase table, the per-name CPU summary and the `RESULT` line.
fn report(rows: &[Row], base: usize, total: f64, cpu: f64, real: usize, what: &str) {
    println!();
    println!("  {:<20} {:>12} {:>12} {:>12} {:>9}", "phase", "peak MiB", "end MiB", "kept MiB", "secs");
    println!("  {:-<20} {:->12} {:->12} {:->12} {:->9}", "", "", "", "", "");
    let mut prev = base;
    // Repeated phases (the χ layers' 24, their stepping's, the witness
    // layer's per-round streams) are summed into the summary below, not
    // printed one by one.
    let mut kept_by: Vec<(&'static str, f64)> = Vec::new();
    for r in rows {
        let kept = mib(r.end) - mib(prev);
        match kept_by.iter_mut().find(|k| k.0 == r.name) {
            Some(k) => k.1 += kept,
            None => kept_by.push((r.name, kept)),
        }
        if !["stmt.chi.", "stmt.step.", "stmt.wit."].iter().any(|p| r.name.starts_with(p)) {
            println!("  {:<20} {:>12.1} {:>12.1} {:>+12.1} {:>9.3}", r.name, mib(r.peak), mib(r.end), kept, r.secs);
        }
        prev = r.end;
    }
    println!("  {:-<20} {:->12} {:->12} {:->12} {:->9}", "", "", "", "", "");
    println!("  {:<20} {:>12.1} {:>12.1} {:>12} {:>9.3}", "total", mib(meter::run_peak()), mib(meter::live()), "", total);
    let peak = meter::run_peak();
    println!(
        "  prover CPU time (user + system): {cpu:.3} s; per real permutation {:.1} us CPU and {:.1} KiB of peak heap",
        1e6 * cpu / real as f64,
        peak as f64 / 1024.0 / real as f64
    );
    println!("  live before the proof (the case, the matrix and the children): {:.1} MiB", mib(base));

    // CPU by phase name, repeated phases summed, largest first: what a
    // change in the total is attributed to.
    // Beside them the bytes its occurrences kept in all (`kept_by`); a
    // sub-phase repeated once a round (`sc.shared.*`, `lin.*`) is one
    // line here. `MEM_PHASES_ALL=1` prints every name.
    let mut by: Vec<(&'static str, f64, f64, usize, usize)> = Vec::new();
    for r in rows {
        match by.iter_mut().find(|b| b.0 == r.name) {
            Some(b) => {
                b.1 += r.cpu;
                b.2 += r.secs;
                b.3 += 1;
                b.4 = b.4.max(r.peak);
            }
            None => by.push((r.name, r.cpu, r.secs, 1, r.peak)),
        }
    }
    by.sort_by(|a, b| b.1.total_cmp(&a.1));
    let show = if std::env::var("MEM_PHASES_ALL").is_ok() { by.len() } else { 20 };
    println!();
    println!("  {:<22} {:>9} {:>9} {:>6} {:>10} {:>10}", "phase (summed)", "cpu s", "wall s", "times", "peak MiB", "kept MiB");
    for (name, cpu, secs, n, pk) in by.iter().take(show) {
        let kept = kept_by.iter().find(|k| k.0 == *name).map_or(0.0, |k| k.1);
        println!("  {name:<22} {cpu:>9.4} {secs:>9.4} {n:>6} {:>10.1} {kept:>+10.1}", mib(*pk));
    }

    // The aggregates a script collects.
    let sum = |pre: &str| -> (f64, f64, usize) {
        rows.iter().filter(|r| r.name.starts_with(pre)).fold((0.0, 0.0, 0), |(c, w, p), r| (c + r.cpu, w + r.secs, p.max(r.peak)))
    };
    let tables = rows.iter().find(|r| r.name == "stmt.tables");
    let kept = |name: &str| kept_by.iter().find(|k| k.0 == name).map_or(0.0, |k| k.1);
    let (chi_c, chi_w, _) = sum("stmt.chi.");
    let (wit_c, wit_w, _) = sum("stmt.wit");
    let (st_c, st_w, st_p) = sum("stmt.step.");
    let (walk_c, walk_w, _) = sum("stmt.step.walk");
    let (inv_c, inv_w, _) = sum("stmt.step.inverse");
    let (pack_c, pack_w, _) = sum("stmt.step.pack");
    println!(
        "RESULT {what} run_peak_mib={:.2} tables_peak_mib={:.2} tables_kept_mib={:.2} tables_wall={:.4} tables_cpu={:.4} \
         step_peak_mib={:.2} step_wall={:.4} step_cpu={:.4} walk_wall={:.4} walk_cpu={:.4} inv_wall={:.4} inv_cpu={:.4} pack_wall={:.4} pack_cpu={:.4} \
         chi_wall={:.4} chi_cpu={:.4} wit_wall={:.4} wit_cpu={:.4} chain_wall={:.4} chain_cpu={:.4} prover_wall={:.4} prover_cpu={:.4}",
        mib(peak),
        tables.map_or(0.0, |r| mib(r.peak)),
        kept("stmt.tables"),
        tables.map_or(0.0, |r| r.secs),
        tables.map_or(0.0, |r| r.cpu),
        mib(st_p),
        st_w,
        st_c,
        walk_w,
        walk_c,
        inv_w,
        inv_c,
        pack_w,
        pack_c,
        chi_w,
        chi_c,
        wit_w,
        wit_c,
        chi_w + wit_w + st_w,
        chi_c + wit_c + st_c,
        total,
        cpu
    );
}

/// **Per-call costs of the SC consumer's matrix faces**, one thread, off
/// the proof: one closed-form evaluation of each bit form as a rider
/// takes it (what each rider round pays twice), and one full pass of
/// each lincheck matrix's column face over the witness cube (what each
/// streamed round of the lincheck pays, plus the phase switch).
fn micro(c: &morps_snark::recursion::case::DeployedCase, bits: &morps_snark::recursion::proof::ScBits<'_>, fold: &DenseFold) {
    use morps_core::testing::rand_point_lo_first;
    use morps_sumcheck::matrix::ColumnWeight;
    use morps_sumcheck::matrix::FoldMatrixProver;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().expect("a pool");
    pool.install(|| {
        let nu_c = c.case.cfg.dims.1;
        let time = |reps: usize, f: &mut dyn FnMut()| {
            let t0 = cpu_secs();
            for _ in 0..reps {
                f();
            }
            (cpu_secs() - t0) / reps as f64
        };
        println!();
        println!("  micro (one thread, CPU):");
        for (name, m) in [("V_bits", &bits.views[0]), ("R_bits", &bits.rest)] {
            let cm = m.closed_mle().expect("closed");
            let (row, col) = (rand_point_lo_first(1, m.nu_rows()), rand_point_lo_first(2, m.nu_cols()));
            let mut sink = F128::ZERO;
            let t = time(20, &mut || sink += cm.mle(&row, &col));
            let t_box = time(20, &mut || drop(m.closed_mle()));
            let (mut fc, mut fr) = (cm.at_col(col.clone()), m.closed_mle().expect("closed").at_row(row.clone()));
            assert_eq!(fc(&row), fr(&col), "the two partial applications agree");
            let t_col = time(20, &mut || sink += fc(&row));
            let t_row = time(20, &mut || sink += fr(&col));
            println!("    {name}: column fixed {:.3} ms, row fixed {:.3} ms an evaluation (at_col / at_row)", 1e3 * t_col, 1e3 * t_row);
            println!(
                "    {name}: closed mle {:.3} ms an evaluation; closed_mle() {:.3} ms a call ({} rows x {} cols)",
                1e3 * t,
                1e3 * t_box,
                m.nu_rows(),
                m.nu_cols()
            );
            std::hint::black_box(sink);
        }
        // The faces the lincheck reads, as the streamed backend builds
        // them: each matrix's row weight spans its own rows
        // (`linrows::prove_streamed_with_riders`). A matrix carried at
        // its own cubes (`Placed::Own`: `level.system` and `R`) has no claim row, so
        // the lincheck never reads its column face and it is not timed.
        let lin = bits.lin(&c.case.cfg);
        let named = c.case.cfg.lin_matrices();
        let faces: [(&str, usize, &dyn ColumnWeight); 3] = [
            ("V_bits", bits.index[0].views, &*lin[0] as &dyn morps_sumcheck::matrix::ColumnWeight),
            ("R_bits", bits.index[0].rest, &*lin[lin.len() - 1]),
            ("unpack", c.statement(&[]).params.unpack, fold),
        ];
        let mut line = format!("    column face, the lanes of 2^{nu_c} columns:");
        for (name, d, m) in faces {
            if !named.contains(&d) {
                line += &format!(" {name} unread (own cubes),");
                continue;
            }
            assert_eq!(m.nu_cols(), nu_c, "a matrix the lincheck reads spans the witness cube");
            let mut es = morps_sumcheck::eqmat::EqSum::new();
            es.push(F128::ONE, rand_point_lo_first(3, m.nu_rows()));
            let rows = morps_sumcheck::matrix::SplitRows::of(&es, m.nu_rows());
            let t = time(2, &mut || {
                let mut lanes = morps_sumcheck::matrix::Lanes::new(1usize << (nu_c - 6));
                m.lanes(&rows.view(), 0, &mut lanes);
                std::hint::black_box(lanes.terms.len());
            });
            line += &format!(" {name} {:.1} ms,", 1e3 * t);
        }
        println!("{}", line.trim_end_matches(','));
    });
}

// ------------------------------------------------------- the bare chain

/// **The bare chain over `2^nu` random inputs**, its tables stepped as
/// the level steps them. No level and no region half: the chain, its
/// witness layer and its accumulation, at the deployed trit depth.
fn run_chain(nu: usize) {
    use morps_iop::keccak::chain::{ChainClaim, Riding, Stepped, prove_chain_with};
    use morps_iop::keccak::prover::WitnessClaims;
    let mut rng = SplitMix(0xC4A1 ^ nu as u64);
    let inputs: Vec<morps_iop::keccak::State> = (0..1usize << nu).map(|_| morps_iop::keccak::State::from_lanes(std::array::from_fn(|_| rng.word()))).collect();
    let tau = rng.point(nu + morps_iop::keccak::layout::STATE_VARS);
    // gamma need not be the true output claim for a measurement: the
    // prover's work does not depend on it, and nothing here verifies.
    let gamma = rng.f128();
    println!();
    println!("=== bare chain, 2^{nu} = {} inputs, ell {} ===", 1usize << nu, morps_snark::recursion::proof::ELL);

    let mut p = Prover::new(b"morps-chain-mem", Plain);
    drop(take_rows());
    let base = meter::start_run();
    let (t0, c0) = (Instant::now(), cpu_secs());
    morps_core::probe::mark("region.chain");
    let c = morps_iop::keccak::layout::split(&tau, nu);
    let (tau_h, v) = (c.instance, morps_iop::keccak::weight::v_tensor_masked(c.state));
    let none = WitnessClaims::none();
    let mut tables = Stepped::forward(&inputs, morps_snark::recursion::proof::ELL);
    let out = prove_chain_with(
        &mut tables,
        &none,
        &mut Riding::none(),
        nu,
        morps_snark::recursion::proof::ELL,
        ChainClaim { tau_h, v: &v, gamma, live: &morps_iop::keccak::live::Live::ones(1, nu) },
        &mut p,
    );
    drop(tables);
    morps_core::probe::mark("region.out");
    std::hint::black_box(&out);
    let total = t0.elapsed().as_secs_f64();
    let cpu = cpu_secs() - c0;
    let rows = take_rows();
    report(&rows, base, total, cpu, 1usize << nu, &format!("chain nu={nu}"));
}

// ------------------------------------------------------ the fixed point

/// `S` of arity `K` under `label` and its CART files, through keygen's
/// cache (`morps_snark::recursion::cache::keygen`), reported.
fn keygen_cached<const K: usize>(label: &[u8]) -> morps_snark::recursion::setup::Key<K> {
    let (found, outcome) = morps_snark::recursion::cache::keygen::<K, Pads>(label, Default::default());
    eprintln!("keygen's cache: {outcome}");
    found
}

/// **A proof of `S` (`K = 1`) or `S₂` (`K = 2`)** (`docs/recursion.md`
/// §9, §10): the artifact from keygen's cache, `K` distinct first proofs
/// under `S`'s key, then the proof over them, as
/// `ProverSetup::prove` builds it, proved under the
/// phase table — the level `tests/fixed_point.rs` meters, less the
/// verification, recording and extraction that follow its prover.
fn run_fixed<const K: usize>() {
    use morps_snark::recursion::fixtures::{deployed_case_in, workload_over};
    const LABEL: &[u8] = b"morps-chain";
    let t0 = Instant::now();
    let found = keygen_cached::<K>(LABEL);
    println!("keygen: {:.1} s", t0.elapsed().as_secs_f64());
    // `K` distinct first proofs under `S`'s key, as the test's chain proves
    // them (`ProverSetup::first`, over fillers): the proof measured is the
    // chain's at depth 1, over two distinct proofs of one shape. With
    // `MEM_PHASES_COPIES` set, over `K` copies of one first proof's child.
    let key = found.art.hash;
    // A proof of `S` is at the PCS `S` records.
    let setup_pcs = morps_pcs::geometry::PcsShape::of_artifact(&found.art.artifact()).expect("S's shape");
    let firsts = {
        let setup = morps_snark::recursion::setup::ProverSetup::<K>::from_key(&found, LABEL).expect("S's setup");
        drop(found);
        setup.firsts("first")
    };
    let children: [morps_snark::recursion::honest::Child; K] = if std::env::var("MEM_PHASES_COPIES").is_ok() {
        std::array::from_fn(|_| firsts[0].child().clone())
    } else {
        std::array::from_fn(|i| firsts[i].child().clone())
    };
    let capacity = firsts.iter().map(|f| f.case().case.aux.capacity()).max().expect("a first proof");
    drop(firsts);

    let mut res = Resident(Vec::new());
    let mut since = meter::live();
    let w = workload_over(children, LABEL, &key, morps_core::channel::NULL_STATE);
    res.step("the workload (workload_over): K children, their openings, absorbed", &mut since);
    let c = deployed_case_in::<K, Pads>(&w, &setup_pcs, w.children[K - 1].aux().len().max(capacity));
    res.step("the case (deployed_case_in, at S's PCS)", &mut since);
    with_proof_parts(&w, &c, |pt| {
        res.step("the level's parts (fold object, statement, owed objects)", &mut since);
        let sc_w: Vec<morps_snark::recursion::consumer::ScWitness<'_>> =
            w.children.iter().map(|ch| morps_snark::recursion::consumer::ScWitness { widths: &ch.plan.widths, z: ch.z() }).collect();
        let wit = ProofWitness { inputs: &c.inputs, dense: &c.dense, aux: &c.aux, sc: &sc_w };
        let lay = &c.case.lowered.hashes.lay;
        let real: usize = lay.classes.iter().map(|k| k.real * k.blocks).sum();
        let (nu_r, nu_c) = c.case.cfg.dims;
        let grid = c.pcs.grid();
        println!();
        println!("=== fixed point, arity {K} ===");
        println!(
            "  workload      {real} real permutations, {} instances on a 2^{} padded axis; D = {} bits; dims ({nu_r}, {nu_c})",
            lay.instances,
            lay.nu,
            c.case.unpack.dense.n_bits()
        );
        println!(
            "  PCS           rows {}, log_domain {}, queries {}, region {} P-rows x {} columns (box {} x {})",
            c.pcs.layout().n_rows,
            c.case.pcs.log_domain,
            c.case.pcs.n_queries,
            grid.committed,
            grid.wit_cols(),
            grid.p_rows,
            grid.wit_cols()
        );
        let sc = c.sc();
        let plan = &w.children[0].plan;
        println!("  resident before the proof, by construction (MiB):");
        for (what, b) in &res.0 {
            println!("    {:>7.2}  {what}", mib(*b));
        }
        println!("  deep sizes (MiB, a clone's heap; x{K} where a child's):");
        let sized: [(&str, usize); 15] = [
            ("child.plan: Plan", deep(&**plan)),
            ("child.z", deep(&w.children[0].z().to_vec())),
            ("child.middle: its level.system", deep(&*w.children[0].middle)),
            ("child.schedule", deep(&w.children[0].schedule.to_vec())),
            ("child.proof", deep(w.children[0].proof())),
            ("w.absorbed", deep(&w.absorbed)),
            ("c.case.lowered.hashes", deep(&c.case.lowered.hashes)),
            ("c.case.unpack.dense", deep(&c.case.unpack.dense)),
            ("c.case.lowered.fixed", deep(&c.case.lowered.fixed)),
            ("c.inputs", deep(&c.inputs)),
            ("c.dense", deep(&c.dense)),
            ("c.aux (stacked)", deep(&c.aux)),
            ("c.case.unpack.bytes", deep(&c.case.unpack.file.bytes())),
            ("sc.mats (V, R, level.system; stacked)", deep(&sc.mats)),
            ("c.case.lowered.steps (consumers)", deep(&c.case.lowered.steps)),
        ];
        for (what, b) in sized {
            println!("    {:>7.2}  {what}", mib(b));
        }
        // One shape, one plan: whether the children hold one copy, and
        // if not whether their copies are equal.
        if K > 1 {
            let one = w.children[1..].iter().all(|ch| std::sync::Arc::ptr_eq(&ch.plan, &w.children[0].plan));
            let same = one || w.children[1..].iter().all(|ch| ch.plan == w.children[0].plan);
            println!(
                "  the children's plans are {}",
                if one {
                    "one, shared"
                } else if same {
                    "equal copies: one could be shared"
                } else {
                    "different"
                }
            );
        }

        let mut p = Prover::keyed(Keyed::new(LABEL, &w.public()), Plain);
        let shape = pt.d.derived::<Pads>(&c.pcs).map(|d| d.shape).expect("the level lays out");
        drop(take_rows());
        let base = meter::start_run();
        let (t0, c0) = (Instant::now(), cpu_secs());
        let (_acc, _file) =
            prove_proof::<Pads>(&c.pcs, &pt.d, &shape, pt.fold, &wit, morps_hash::prg::ProverSeed::pinned(0).child("fixed_point.level", 0), &mut p)
                .expect("the fixed point's level proves");
        let total = t0.elapsed().as_secs_f64();
        let cpu = cpu_secs() - c0;
        let rows = take_rows();
        let peak = meter::run_peak();
        if std::env::var("MEM_PHASES_ALL").is_ok() {
            report(&rows, base, total, cpu, real, &format!("fixed K={K}"));
        }
        coarse(&rows, base);
        println!("RESULT fixed K={K} peak_above_start_mib={:.2} base_mib={:.2} prover_wall={total:.4} prover_cpu={cpu:.4}", mib(peak - base), mib(base));
        // `MEM_PHASES_REPS=N`: N more proofs of the level, after a warm-up,
        // as `loop` times the deployed proof.
        if let Some(reps) = std::env::var("MEM_PHASES_REPS").ok().and_then(|s| s.parse::<usize>().ok()) {
            loop_report(reps, &format!("fixed K={K}"), || {
                let mut p = Prover::keyed(Keyed::new(LABEL, &w.public()), Plain);
                drop(take_rows());
                let (t0, c0) = (Instant::now(), cpu_secs());
                let _ = prove_proof::<Pads>(&c.pcs, &pt.d, &shape, pt.fold, &wit, morps_hash::prg::ProverSeed::pinned(0).child("fixed_point.level", 0), &mut p)
                    .expect("the fixed point's level proves");
                let (wall, cpu) = (t0.elapsed().as_secs_f64(), cpu_secs() - c0);
                (wall, cpu, take_rows(), p.log().to_vec())
            });
        }
    });
}

/// **The prover's setup, then one proof through it** (`docs/setup-phase.md`):
/// keygen's key directory and `K` first proofs over fillers, the
/// setup built from the directory alone, its wall and CPU time and its peak above
/// the live bytes it started over, then one proof over those children at
/// their depth, the same.
fn run_setup<const K: usize>() {
    use morps_snark::recursion::cache;
    use morps_snark::recursion::setup::ProverSetup;
    const LABEL: &[u8] = b"morps-chain";
    let found = keygen_cached::<K>(LABEL);
    let dir = cache::kept(&found);
    let firsts = {
        let setup = morps_snark::recursion::setup::ProverSetup::<K>::from_key(&found, LABEL).expect("S's setup");
        drop(found);
        setup.firsts("first")
    };
    let children: [morps_snark::recursion::honest::Child; K] = std::array::from_fn(|i| firsts[i].child().clone());
    let art = firsts[0].art().bytes.clone();
    drop(firsts);
    for rep in 0..2 {
        let base = meter::start_run();
        let (t0, c0) = (Instant::now(), cpu_secs());
        let setup = ProverSetup::<K>::new(&art, &dir, LABEL).expect("the setup");
        let (wall, cpu) = (t0.elapsed().as_secs_f64(), cpu_secs() - c0);
        let (peak, kept) = (meter::run_peak() - base, meter::live().wrapping_sub(base));
        println!("SETUP K={K} rep={rep} wall={wall:.4} cpu={cpu:.4} peak_mib={:.2} kept_mib={:.2} start_mib={:.2}", mib(peak), mib(kept), mib(base));
        let base = meter::start_run();
        let (t0, c0) = (Instant::now(), cpu_secs());
        let proof = setup.prove(children.clone(), &Default::default(), morps_hash::prg::ProverSeed::pinned(0).child("mem_phases.setup", rep));
        let (wall, cpu) = (t0.elapsed().as_secs_f64(), cpu_secs() - c0);
        println!(
            "PROVE K={K} rep={rep} wall={wall:.4} cpu={cpu:.4} peak_mib={:.2} start_mib={:.2} proof_bytes={}",
            mib(meter::run_peak() - base),
            mib(base),
            proof.proof().stream.len()
        );
    }
}

/// **The verifier's setup, then a proof verified through it, beside the
/// decider** (`docs/setup-phase.md` §3.4): keygen's `S` and files, a first
/// proof made over fillers, then the native verifier's setup built from `S`
/// and its files alone and the proof verified from its bytes, and the
/// decider's store, admission and decision of the same bytes — each with its
/// wall and CPU time and its peak above the live bytes it started over.
fn run_vsetup<const K: usize>() {
    use morps_snark::recursion::setup::{ProverSetup, VerifierSetup};
    const LABEL: &[u8] = b"morps-chain";
    let key = keygen_cached::<K>(LABEL);
    let first =
        ProverSetup::<K>::from_key(&key, LABEL).expect("the setup").first(&Default::default(), morps_hash::prg::ProverSeed::pinned(0).child("vsetup", 0));
    let art = first.art().artifact();
    let shape = art.file_shape().expect("S's file shape");
    let header = morps_artifact::file::Header { artifact: first.art().hash, public: first.child().public.clone(), label: LABEL.to_vec() };
    let bytes = first.child().proof().write(&header, &shape).expect("the proof writes");
    let state = first.state();
    let carts: Vec<(String, Vec<u8>)> = key.carts.0.iter().filter(|(n, _)| n.ends_with(".cart")).map(|(n, b)| (n.clone(), b.to_vec())).collect();
    drop(first);
    let measure = |what: &str, f: &mut dyn FnMut()| {
        let base = meter::start_run();
        let (t0, c0) = (Instant::now(), cpu_secs());
        f();
        println!(
            "VSETUP K={K} {what:<26} wall={:.4} cpu={:.4} peak_mib={:.2} kept_mib={:.2}",
            t0.elapsed().as_secs_f64(),
            cpu_secs() - c0,
            mib(meter::run_peak() - base),
            mib(meter::live().wrapping_sub(base))
        );
    };
    for rep in 0..2 {
        println!("rep {rep}");
        let mut setup = None;
        measure("native: setup", &mut || setup = Some(VerifierSetup::<K>::from_key(&key, LABEL).expect("the verifier's setup")));
        let setup = setup.expect("built");
        measure("native: verify", &mut || {
            let _ = setup.verify(&bytes, &state).expect("the proof verifies");
        });
        drop(setup);
        let mut decider = None;
        measure("decider: store + admit", &mut || {
            let mut store = morps_cart::store::MatrixStore::new();
            for (n, b) in &carts {
                store.add(n.clone().into(), morps_cart::AlignedBytes::from_slice(b)).expect("the file indexes");
            }
            let mut d = morps_decider::Decider::new(store, morps_snark::recursion::leaf_table());
            d.admit(&key.art.bytes).expect("admitted");
            decider = Some(d);
        });
        let decider = decider.expect("built");
        measure("decider: decide", &mut || {
            decider
                .decide(&bytes, morps_decider::Expected { label: LABEL, params: &[], state: morps_decider::State::Is(state), role: morps_decider::RoleId(0) })
                .expect("decided");
        });
    }
}

/// **One whole proof of `S`, end to end** (the prover audit): the
/// artifact and `K` distinct first proofs as [`run_fixed`] takes
/// them, then `S`'s setup proving over them — the harness's every step (the
/// workload, the case, the level's parts, the prove, the fill) — timed
/// by the `h.*` marks the fixture carries, the prover's own phases under
/// [`coarse`]. `reps` proofs are run, each at depth 1 over the same first
/// proofs.
fn run_proof<const K: usize>(reps: usize) {
    use morps_snark::recursion::chain::proof_seed;
    use morps_snark::recursion::setup::ChainProof;
    const LABEL: &[u8] = b"morps-chain";
    let t0 = Instant::now();
    let found = keygen_cached::<K>(LABEL);
    println!("keygen: {:.1} s", t0.elapsed().as_secs_f64());
    let setup = morps_snark::recursion::setup::ProverSetup::<K>::from_key(&found, LABEL).expect("S's setup");
    drop(found);
    let firsts = setup.firsts("first");
    // `LEVEL_EMPTY=N`: the proof's last `N` slots empty, a dummy child in
    // each (`docs/recursion.md`).
    let empty = std::env::var("LEVEL_EMPTY").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(0).min(K);
    let files: Vec<Vec<u8>> = firsts.iter().map(|l| l.file().expect("a first proof's file")).collect();
    let none = morps_snark::recursion::app::Step::default();
    let over = |prevs: &[ChainProof<K>], k: u64| {
        if empty == 0 {
            setup.prove(std::array::from_fn(|i| prevs[i].child().clone()), &Default::default(), proof_seed(k))
        } else {
            setup.prove_step_files(std::array::from_fn(|i| (i + empty < K).then(|| &files[i][..])), &none, proof_seed(k)).expect("the proof over empty slots")
        }
    };
    println!("the first proofs, over fillers: {:.1} s", t0.elapsed().as_secs_f64());
    // `LEVEL_SAMPLE=SECS`: macOS `sample` attached to this process for
    // `SECS` seconds from here, its call tree to `LEVEL_SAMPLE_OUT`.
    // The sampler is waited on at the end, so it writes its file whole.
    let mut sampler = std::env::var("LEVEL_SAMPLE").ok().map(|secs| {
        let out = std::env::var("LEVEL_SAMPLE_OUT").unwrap_or_else(|_| "level.sample.txt".into());
        std::process::Command::new("sample")
            .args([std::process::id().to_string(), secs, "1".into(), "-mayDie".into(), "-file".into(), out])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("sample starts")
    });
    // `LEVEL_DEPTH=D`: the chain run on past depth 1 to depth `D`, `K`
    // levels a depth, each over the depth before's, the harness phases
    // that read the chain's files below printed per depth.
    if let Some(depth) = std::env::var("LEVEL_DEPTH").ok().and_then(|s| s.parse::<usize>().ok()) {
        let mut cur: Vec<ChainProof<K>> = firsts.into_iter().collect();
        for d in 2..=depth {
            drop(take_rows());
            let (t, c) = (Instant::now(), cpu_secs());
            let next_proofs: Vec<ChainProof<K>> = (0..K).map(|i| over(&cur, 0x200 + (d * K + i) as u64)).collect();
            let (wall, cpu) = (t.elapsed().as_secs_f64() / K as f64, (cpu_secs() - c) / K as f64);
            let rows = take_rows();
            let get = |n: &str| rows.iter().filter(|r| r.name == n).map(|r| r.secs).sum::<f64>() / K as f64 * 1e3;
            println!(
                "DEPTH L{d} K={K}: level {wall:.3} s wall {cpu:.3} s cpu; ms: census {:.1} statement {:.1} fill.answers {:.1} parts.fold {:.1} prove {:.1} extract {:.1} record {:.1}",
                get("h.case.census"),
                get("h.parts.statement"),
                get("h.fill.answers"),
                get("h.parts.fold"),
                get("fixed_point.prove"),
                get("h.sys.extract"),
                get("h.record")
            );
            cur = next_proofs;
        }
        if let Some(s) = sampler.as_mut() {
            s.wait().expect("the sampler ends");
        }
        return;
    }
    for rep in 0..reps {
        drop(take_rows());
        let (t, c) = (Instant::now(), cpu_secs());
        let l2 = over(&firsts, 0x100 + rep as u64);
        let (wall, cpu) = (t.elapsed().as_secs_f64(), cpu_secs() - c);
        let rows = take_rows();
        drop(l2);
        if std::env::var("MEM_PHASES_ALL").is_ok() {
            println!("  every mark: name, wall s, cpu s");
            for r in &rows {
                println!("    {:<36} {:>9.5} {:>9.5}", r.name, r.secs, r.cpu);
            }
        }
        println!();
        println!("=== level K={K}, rep {rep}: {wall:.3} s wall, {cpu:.3} s cpu, threads {} ===", rayon::current_num_threads());
        proof_table(&rows);
        let a = rows.iter().position(|r| r.name == "fixed_point.prove").expect("the prove mark");
        let b = rows.iter().position(|r| r.name == "fixed_point.proved").expect("the proved mark");
        coarse(&rows[a + 1..b], rows[a].end);
        let prove = rows[a..b].iter().map(|r| r.secs).sum::<f64>();
        let prove_cpu = rows[a..b].iter().map(|r| r.cpu).sum::<f64>();
        println!("RESULT level K={K} rep={rep} wall={wall:.4} cpu={cpu:.4} prove={prove:.4} prove_cpu={prove_cpu:.4}");
    }
    time_verify(&over(&firsts, 0x300));
    if let Some(s) = sampler.as_mut() {
        s.wait().expect("the sampler ends");
    }
}

/// **The native verifier of the level `l`**, the best of five:
/// `verify_proof` on the level's file — the compiled tape's walk, its tape
/// decoded once, as a verifier holds its key — and beside it the
/// derivation the verifier does not run (`CompiledShape::derived`, the prover's
/// once a shape: the source tape recorded and compiled).
fn time_verify<const K: usize>(l: &morps_snark::recursion::setup::ChainProof<K>) {
    use morps_snark::recursion::setup::with_proof_parts;
    let public = l.workload().public();
    let tape = l.tape();
    let shape = l.compiled_shape();
    with_proof_parts(l.workload(), l.case(), |pt| {
        let (mut best, mut best_derive) = (f64::MAX, f64::MAX);
        for _ in 0..5 {
            let t = Instant::now();
            let _ = morps_snark::recursion::proof::verify_proof::<Pads>(
                &pt.c.pcs,
                &pt.d,
                shape,
                (tape, &l.workload().key),
                Keyed::new(l.label(), &public),
                l.proof(),
            )
            .expect("the level verifies");
            best = best.min(t.elapsed().as_secs_f64());
            let t = Instant::now();
            pt.d.derived::<Pads>(&pt.c.pcs).map(|d| d.shape).expect("lays out");
            best_derive = best_derive.min(t.elapsed().as_secs_f64());
        }
        println!("VERIFY K={K}: verify_proof {:.1} ms; LevelShape::derive {:.1} ms (best of 5)", best * 1e3, best_derive * 1e3);
    });
}

/// The harness's `h.*` phases: every row after an `h.*` or
/// `fixed_point.*` mark is its, the prove's (between `fixed_point.prove`
/// and `fixed_point.proved`) one row.
fn proof_table(rows: &[Row]) {
    let mut out: Vec<(&'static str, f64, f64, usize, usize, usize)> = Vec::new();
    let mut cur: &'static str = "(start)";
    let start = rows.first().map_or(0, |r| r.end);
    for r in rows {
        if r.name.starts_with("h.") || r.name.starts_with("fixed_point.") {
            cur = r.name;
        }
        match out.iter_mut().find(|o| o.0 == cur) {
            Some(o) => {
                o.1 += r.secs;
                o.2 += r.cpu;
                o.3 += 1;
                o.4 = o.4.max(r.peak);
                o.5 = r.end;
            }
            None => out.push((cur, r.secs, r.cpu, 1, r.peak, r.end)),
        }
    }
    let (tw, tc): (f64, f64) = out.iter().fold((0.0, 0.0), |a, o| (a.0 + o.1, a.1 + o.2));
    println!("  {:<30} {:>8} {:>8} {:>6} {:>9} {:>9}", "harness phase", "wall s", "cpu s", "marks", "peak MiB", "end MiB");
    for (n, w, c, k, pk, e) in out {
        println!("  {n:<30} {w:>8.4} {c:>8.4} {k:>6} {:>9.2} {:>9.2}", mib(pk.saturating_sub(start)), mib(e.saturating_sub(start)));
    }
    println!("  {:<30} {tw:>8.4} {tc:>8.4}", "(sum)");
}

/// **The prover's phases, coarse**: consecutive marks of one group merged
/// — the zero-knowledge walk of the verifier (`v.*`, and the `region.*`
/// marks inside it), the commitment, the SC consumer's setup, rounds and
/// short sumcheck, the pipeline, the chain's χ layers, the witness layer,
/// the lincheck, the opening — each with its peak and what it kept, all
/// in MiB above the prover's start, and its wall and CPU time.
fn coarse(rows: &[Row], base: usize) {
    let mut verifier = false;
    let mut last = "other";
    let mut group = |n: &str| -> &'static str {
        if n.starts_with("v.") {
            verifier = true;
        } else if !n.starts_with("region.") {
            verifier = false;
        }
        if verifier {
            return "zk walk (v.*)";
        }
        // A fold schedule's marks are its caller's: the map accumulation's
        // or the statement's folds.
        if n.starts_with("fold.") {
            return last;
        }
        last = match n {
            _ if n.starts_with("keccak.") || n == "level.layout" => "setup + words",
            "level.grid" => "level.grid",
            "level.commit" | "pcs.commit.cells" | "pcs.commit.grid" => "commit: cells, grid",
            "pcs.commit.encode" => "commit: encode",
            "pcs.commit.merkle" => "commit: merkle",
            "level.bind" | "level.riders.row" | "level.statement" => "bind, row riders",
            "stmt.tables" => "stmt.tables",
            "stmt.consumers" | "stmt.cons.query" | "stmt.cons.path" => "query + path",
            "stmt.cons.sc" | "sc.rest_rows" | "sc.views" => "sc setup (R, V)",
            _ if n.starts_with("sc.shared.") => "sc shared rounds",
            "sc.landing" | "sc.view_rounds" => "sc landing, view rounds",
            _ if n.starts_with("sc.short.") || n == "sc.end" => "sc short sumcheck",
            "stmt.incoming" | "region.fixed" | "region.select.preimages" | "region.split" | "region.x_value" | "region.select.hashes" => {
                "pipeline: selectors, split"
            }
            _ if n == "region.chain" || n.starts_with("stmt.chi.") || n.starts_with("stmt.step.") => "chain chi layers",
            _ if n.starts_with("stmt.wit") => "witness layer",
            "stmt.accum" | "region.out" => "map accumulation",
            "stmt.folds" => "statement folds",
            "level.riders.col" => "column riders",
            _ if n == "level.lincheck" || n.starts_with("lin.") => "lincheck",
            "level.fold" | "level.terminal" => "level fold, terminal",
            _ if n == "level.opening" || n.starts_with("pcs.open.") => "opening",
            "level.end" => "end",
            _ => "other",
        };
        last
    };
    // (group, peak, end, kept, wall, cpu, marks)
    let mut out: Vec<(&'static str, usize, usize, f64, f64, f64, usize)> = Vec::new();
    let mut prev = base;
    for r in rows {
        let g = group(r.name);
        let kept = mib(r.end) - mib(prev);
        prev = r.end;
        match out.last_mut() {
            Some(o) if o.0 == g => {
                o.1 = o.1.max(r.peak);
                o.2 = r.end;
                o.3 += kept;
                o.4 += r.secs;
                o.5 += r.cpu;
                o.6 += 1;
            }
            _ => out.push((g, r.peak, r.end, kept, r.secs, r.cpu, 1)),
        }
    }
    println!();
    println!("  coarse phases, MiB above the prover's start ({:.1} MiB):", mib(base));
    println!("  {:<30} {:>9} {:>9} {:>9} {:>8} {:>8} {:>6}", "phase", "peak", "end", "kept", "wall s", "cpu s", "marks");
    for (g, peak, end, kept, wall, cpu, n) in out {
        println!("  {g:<30} {:>9.1} {:>9.1} {kept:>+9.1} {wall:>8.3} {cpu:>8.3} {n:>6}", mib(peak.saturating_sub(base)), mib(end.saturating_sub(base)));
    }
}

/// **The pure-pad modes on one level** (`docs/zk-pads.md` §14 U15): the
/// decider's small level (`morps_snark::testing::on_disk::world`, two
/// committed children) proved in each mode — `Pads`, `Clear` — `reps`
/// times; per mode the prover's best CPU and wall time, its heap peak above
/// its start, the proof's stream and trailer bytes, and the native
/// verifier's best time (the compiled tape's walk). Run
/// single-threaded to compare CPU.
fn run_pads(reps: usize) {
    use morps_artifact::mode::Clear;
    use morps_core::testing::SplitMix;
    use morps_core::transcript::Keyed;
    use morps_core::wire::ProofReader;
    use morps_snark::Draw;
    use morps_snark::testing::on_disk::{LABEL, SEED, child, record_pcs, world};
    use morps_snark::{CompiledShape, NoStatement, ProofContext, ProveIn};
    use morps_sumcheck::matrix::{FoldMatrixProver, OffsetLifted};
    let w = world(SEED);
    let (r, c) = w.cfg.dims;
    let l1 = OffsetLifted::new(&w.m1, r, c, 0);
    let lid = OffsetLifted::new(&w.id, r, c, 0);
    let all: Vec<&dyn FoldMatrixProver> = vec![&w.m0, &l1, &lid];
    let mut rng = SplitMix(9);
    let (a, b) = (child(&w, &mut rng), child(&w, &mut rng));
    let witness = rng.bits(1 << 10);
    let wit = ProveIn { statement: &NoStatement, bits: morps_snark::WitnessIn::Dense { matrices: &all, witness: &witness }, children: &[&a, &b] };
    let best = |f: &mut dyn FnMut()| {
        let (mut cpu, mut wall) = (f64::MAX, f64::MAX);
        for _ in 0..reps {
            let (c0, t0) = (cpu_secs(), Instant::now());
            f();
            cpu = cpu.min(cpu_secs() - c0);
            wall = wall.min(t0.elapsed().as_secs_f64());
        }
        (cpu, wall)
    };
    let line = |what: &str, peak: usize, (cpu, wall): (f64, f64), stream: usize, opened: usize, (vcpu, vwall): (f64, f64)| {
        println!(
            "RESULT pads {what:<10} prove cpu {:.2} ms wall {:.2} ms heap peak {:.3} MiB | proof stream {stream} B, {opened} columns opened | verify cpu {:.2} ms wall {:.2} ms",
            cpu * 1e3,
            wall * 1e3,
            mib(peak),
            vcpu * 1e3,
            vwall * 1e3
        );
    };
    type Best<'a> = &'a dyn Fn(&mut dyn FnMut()) -> (f64, f64);
    type Line<'a> = &'a dyn Fn(&str, usize, (f64, f64), usize, usize, (f64, f64));
    fn padded<M: Draw<Pcs: morps_pcs::mode::Mode>>(
        w: &morps_snark::testing::on_disk::World,
        all: &[&dyn FoldMatrixProver],
        wit: &ProveIn<'_, NoStatement>,
        best: Best<'_>,
        line: Line<'_>,
        what: &str,
    ) {
        let pcs = record_pcs::<M::Pcs>();
        let shape = CompiledShape::derived::<M, _, _>(&pcs, &w.cfg, &NoStatement, all, morps_core::cs::regions::Regions::for_grid(&pcs.grid()))
            .map(|d| d.shape)
            .unwrap();
        let ctx = ProofContext { statement: &NoStatement, cfg: &w.cfg, deferred: all, shape: &shape };
        let prove = |key: &[u8; 32]| {
            let mut p = morps_core::channel::Prover::keyed(Keyed::new(LABEL, key), Plain);
            morps_snark::prove::<M, _, _, _>(&pcs, &ctx, wit, morps_hash::prg::ProverSeed::pinned(3), &mut p).unwrap().1
        };
        let f0 = prove(&[0u8; 32]);
        let mut tv = morps_core::channel::Verifier::keyed(Keyed::new(LABEL, &[0u8; 32]), morps_core::trace::Trace::new(), ProofReader::new(&f0.stream));
        let tape = morps_snark::trace::<M, _, _>(&pcs, &ctx, &f0, &mut tv).unwrap();
        let (bytes, art) = morps_snark::artifact::emit::<M, _>(&tape, &pcs, &ctx, &[]).unwrap();
        let base = meter::start_run();
        let file = prove(&art.hash);
        let peak = meter::run_peak() - base;
        let t = best(&mut || drop(prove(&art.hash)));
        let v = best(&mut || drop(morps_snark::verify::<M, _, _>(&pcs, &ctx, (&art.tape, &art.hash), Keyed::new(LABEL, &art.hash), &file).unwrap()));
        line(what, peak, t, file.stream.len(), file.opened.columns().len(), v);
        let census = shape.compiled.census(shape.source.tape().expect("the source decodes").checks.len());
        println!("CENSUS pads {what}: {census:?}; artifact {} B; grid cells {}", bytes.len(), shape.level.layout.n_cells);
    }
    padded::<Pads>(&w, &all, &wit, &best, &line, "Pads");
    padded::<Clear>(&w, &all, &wit, &best, &line, "Clear");
}

/// `loop REPS`: the deployed proof proved `REPS` times over one
/// case ([`loop_report`]).
fn run_loop(reps: usize) {
    let w = deployed_workload();
    let c = deployed_case(&w);
    with_proof_parts(&w, &c, |pt| {
        let (c, d, fold) = (pt.c, &pt.d, pt.fold);
        let wit = ProofWitness {
            inputs: &c.inputs,
            dense: &c.dense,
            aux: &c.aux,
            sc: &[morps_snark::recursion::consumer::ScWitness { widths: &w.children[0].plan.widths, z: w.children[0].z() }],
        };
        let shape = d.derived::<Pads>(&c.pcs).map(|d| d.shape).expect("the level lays out");
        loop_report(reps, "deployed", || {
            let mut p = Prover::keyed(Keyed::new(b"morps-deployed", &w.public()), Plain);
            drop(take_rows());
            let (t0, c0) = (Instant::now(), cpu_secs());
            let _ = prove_proof::<Pads>(&c.pcs, d, &shape, fold, &wit, morps_hash::prg::ProverSeed::pinned(DEPLOYED_SEED), &mut p)
                .expect("the deployed proof proves");
            let (wall, cpu) = (t0.elapsed().as_secs_f64(), cpu_secs() - c0);
            (wall, cpu, take_rows(), p.log().to_vec())
        });
    });
}

/// `REPS` proofs after a warm-up, `one` proving once and returning its wall
/// and CPU seconds, its phase rows and its stream: every stream must equal
/// the first's. Prints the phases' mean wall and CPU a proof and a `LOOP`
/// line (medians and means) for a script.
fn loop_report(reps: usize, what: &str, mut one: impl FnMut() -> (f64, f64, Vec<Row>, Vec<u8>)) {
    let install = rayon::current_thread_index().is_some();
    let mut first: Option<Vec<u8>> = None;
    let (mut walls, mut cpus) = (Vec::new(), Vec::new());
    let mut by: Vec<(&'static str, f64, f64, usize)> = Vec::new();
    for i in 0..=reps {
        let (wall, cpu, rows, log) = one();
        match &first {
            None => first = Some(log),
            Some(f) => assert!(*f == log, "proof {i}'s stream differs from the first's"),
        }
        if i == 0 {
            continue;
        }
        walls.push(wall);
        cpus.push(cpu);
        for r in &rows {
            match by.iter_mut().find(|b| b.0 == r.name) {
                Some(b) => {
                    b.1 += r.cpu;
                    b.2 += r.secs;
                    b.3 += 1;
                }
                None => by.push((r.name, r.cpu, r.secs, 1)),
            }
        }
    }
    let n = reps as f64;
    by.sort_by(|a, b| b.2.total_cmp(&a.2));
    println!();
    println!("  {:<22} {:>9} {:>9} {:>6}   (ms a proof, mean of {reps})", "phase (summed)", "wall", "cpu", "times");
    let show = if std::env::var("MEM_PHASES_ALL").is_ok() { by.len() } else { 25 };
    for (name, cpu, secs, k) in by.iter().take(show) {
        println!("  {name:<22} {:>9.3} {:>9.3} {:>6}", 1e3 * secs / n, 1e3 * cpu / n, k / reps);
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let (mw, mc) = (walls.iter().sum::<f64>() / n, cpus.iter().sum::<f64>() / n);
    let (dw, dc) = (med(&mut walls), med(&mut cpus));
    let digest: u64 = {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        first.as_ref().expect("a proof").hash(&mut h);
        h.finish()
    };
    println!(
        "LOOP {what} threads={} install={install} reps={reps} wall_med_ms={:.2} wall_mean_ms={:.2} cpu_med_ms={:.2} cpu_mean_ms={:.2} stream={digest:016x}",
        rayon::current_num_threads(),
        1e3 * dw,
        1e3 * mw,
        1e3 * dc,
        1e3 * mc
    );
}

// ------------------------------------------------------- the cold start

/// The cold start's application: `none`, the library's `counter` (arity
/// one), or `merge` (arity two: a leaf and a sum of two children's values,
/// `tests/app.rs`'s).
mod cold_app {
    use morps_snark::recursion::app::cs::{Class, Cs, Field, Fill, Preimage, Shape};
    use morps_snark::recursion::app::gadget::add;
    use morps_snark::recursion::app::{Builder, Step, counter};
    use morps_snark::wiring::padded::AppRows;
    use std::sync::Arc;

    const VALUE: Field = Field::new(0, 8);
    pub const CLASS: Class = Class { hashes: 8, lg_t: 2 };

    fn leaf<C: Cs<Witness = (u64, u64)>>(mut cs: C) -> C::Done {
        let c = &mut cs;
        let mut value = Preimage::record(c, 0);
        value.input(c, VALUE, |w| w.0.to_le_bytes().to_vec());
        let state = value.finish(c);
        cs.output(&state)
    }

    fn merge<C: Cs<Witness = (u64, u64)>>(mut cs: C) -> C::Done {
        let c = &mut cs;
        let mut value = Preimage::record(c, 0);
        let open = |c: &mut C, child: u32, v: fn(&(u64, u64)) -> u64| {
            let mut p = Preimage::record(c, 0);
            let bits = p.input(c, VALUE, move |w| v(w).to_le_bytes().to_vec());
            let opened = p.finish(c);
            c.child_is(child, &opened);
            bits
        };
        let a = open(c, 0, |w| w.0);
        let b = open(c, 1, |w| w.1);
        let sum = add(c, &a, &b);
        value.set(c, VALUE, &sum);
        let state = value.finish(c);
        cs.output(&state)
    }

    /// The rows of `name` at arity `k`.
    pub fn rows(name: &str, k: usize) -> Arc<AppRows> {
        match (name, k) {
            ("none", _) => Arc::new(AppRows::default()),
            ("counter", 1) => counter::rows(),
            ("merge", 2) => {
                let mut b = Builder::new(CLASS.hashes);
                b.transition(|t| {
                    leaf::<Shape<(u64, u64)>>(Shape::new(t));
                });
                b.transition(|t| {
                    merge::<Shape<(u64, u64)>>(Shape::new(t));
                });
                b.build()
            }
            _ => panic!("app none | counter (K = 1) | merge (K = 2), not {name} at K = {k}"),
        }
    }

    /// The first proofs' steps (`None` without an application).
    pub fn first(name: &str, i: usize) -> Option<Step> {
        match name {
            "none" => None,
            "counter" => Some(counter::step(counter::GENESIS, 0)),
            "merge" => Some(leaf(Fill::new(CLASS, &(3 + i as u64, 0), &[], &[], 0)).expect("a leaf").step),
            _ => unreachable!(),
        }
    }

    /// The cold proof's step over the first proofs.
    pub fn next(name: &str) -> Step {
        match name {
            "none" => Step::default(),
            "counter" => counter::step(counter::INCREMENT, 0),
            "merge" => merge(Fill::new(CLASS, &(3, 4), &[counter::state(3), counter::state(4)], &[], 1)).expect("a merge").step,
            _ => unreachable!(),
        }
    }
}

/// The cold start's label.
fn cold_label(app: &str) -> Vec<u8> {
    format!("morps-cold-{app}").into_bytes()
}

/// **`cold emit K APP DIR`**: `S` of arity `K` with application `APP`
/// through keygen's cache, its key directory written to `DIR/key`, and
/// `K` first proofs' files to `DIR/child{i}`: what a cold prover reads.
fn cold_emit<const K: usize>(app: &str, dir: &std::path::Path) {
    use morps_snark::recursion::cache;
    let label = cold_label(app);
    let (key, outcome) = cache::keygen::<K, Pads>(&label, cold_app::rows(app, K));
    eprintln!("keygen's cache: {outcome}");
    emit(&key, app, &label, dir);
}

/// `key`'s directory written to `dir/key` and its `K` first proofs to
/// `dir/child{i}` ([`cold_emit`]).
fn emit<const K: usize>(key: &morps_snark::recursion::setup::Key<K>, app: &str, label: &[u8], dir: &std::path::Path) {
    use morps_snark::recursion::cache;
    use morps_snark::recursion::setup::ProverSetup;
    let setup = ProverSetup::<K>::from_key(key, label).expect("S's setup");
    cache::write(&dir.join("key"), &cache::kept(key)).expect("the key directory writes");
    for i in 0..K {
        let seed = morps_hash::prg::ProverSeed::pinned(0).child("cold.first", i as u64);
        let first = match cold_app::first(app, i) {
            None => setup.first(&Default::default(), seed),
            Some(step) => setup.first(&step, seed),
        };
        std::fs::write(dir.join(format!("child{i}")), first.file().expect("the proof writes")).expect("the child writes");
    }
    println!("cold emit K={K} app={app}: {}", dir.display());
}

// ------------------------------------------------------- the scoreboard

/// One scoreboard line: `SCORE K APP METRIC COLD WARM UNIT` (`-` where a
/// figure has one value).
fn line(k: usize, app: &str, metric: &str, cold: f64, warm: Option<f64>, unit: &str) {
    let warm = warm.map_or("-".to_string(), |w| format!("{w:.3}"));
    println!("SCORE K={k} app={app} {metric} {cold:.3} {warm} {unit}");
}

/// Rows' CPU ms by name, summed.
fn by_name(rows: &[Row]) -> std::collections::BTreeMap<&'static str, f64> {
    let mut m = std::collections::BTreeMap::new();
    rows.iter().for_each(|r| *m.entry(r.name).or_insert(0.0) += r.cpu * 1e3);
    m
}

/// The setup's parts, by the marks that open them (`recursion::setup`, `cache`).
const SETUP: [(&str, &[&str]); 11] = [
    ("setup.key", &["h.setup.store"]),
    ("setup.decode", &["h.setup.key"]),
    ("setup.image", &["h.setup.child"]),
    ("setup.layout", &["h.setup.layout"]),
    ("setup.plan", &["h.sys.image", "h.sys.plan"]),
    ("setup.level_system", &["h.setup.system"]),
    ("setup.vr", &["h.setup.vr", "h.case.sc.rest", "h.case.sc.views", "h.case.sc.mats"]),
    ("setup.pcs", &["h.setup.pcs"]),
    ("setup.unpack", &["h.setup.unpack"]),
    ("setup.lower", &["h.setup.lower"]),
    ("setup.statement", &["h.parts.statement"]),
];

/// A proof's work outside its prover that reads the children's proofs.
const WITNESS: [(&str, &[&str]); 4] = [
    ("wit.parse", &["h.parse"]),
    ("wit.run", &["h.reload", "h.read"]),
    ("wit.gather", &["h.fill.eval", "h.fill.end"]),
    ("wit.workload", &["h.wl.honest", "h.case.aux", "h.case.states"]),
];

/// Named CPU ms.
type Parts = Vec<(&'static str, f64)>;

/// A proof's rows split: the named parts, the prover less its query grind,
/// the grind, the output (from `fixed_point.proved` on), and every other row
/// outside the prover by name (work that reads no child's proof).
fn proof_parts(rows: &[Row]) -> (Parts, Parts) {
    let at = |n: &str| rows.iter().position(|r| r.name == n).unwrap_or(rows.len());
    let (a, b) = (at("fixed_point.prove"), at("fixed_point.proved"));
    let ms = |rs: &[Row]| rs.iter().map(|r| r.cpu * 1e3).sum::<f64>();
    let grind: f64 = rows[a..b].iter().filter(|r| r.name == "pcs.open.grind").map(|r| r.cpu * 1e3).sum();
    let outside = by_name(&rows[..a]);
    let named: Vec<&str> = WITNESS.iter().flat_map(|(_, m)| m.iter().copied()).collect();
    let mut parts: Vec<(&str, f64)> = WITNESS.iter().map(|(n, m)| (*n, m.iter().filter_map(|x| outside.get(x)).sum())).collect();
    parts.extend([("prove.less_grind", ms(&rows[a..b]) - grind), ("prove.grind", grind), ("output", ms(&rows[b..]))]);
    (parts, outside.into_iter().filter(|(n, _)| !named.contains(n)).collect())
}

/// The median.
fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).expect("a number"));
    v[v.len() / 2]
}

/// **`score K APP DIR [REPS]`, the scoreboard**: keygen into a fresh cache
/// (`DIR/kg`), its key directory and first proofs written to `DIR`
/// ([`emit`]), the directory's bytes by role and the library's lines, then
/// one fresh process (`score-run`) for the setup and the proof, cold (its
/// first) and warm (the median of `REPS` more). One `SCORE` line a metric,
/// CPU ms. Timers are the `morps_core::probe` marks, a `OnceLock` read and
/// a branch a mark when no handler is installed. Library lines: every
/// `*.rs` under a `morps-*/src`, less `tests.rs` files and each
/// `#[cfg(test)]` module to its closing brace.
fn score<const K: usize>(app: &str, dir: &std::path::Path, reps: usize) {
    use morps_snark::recursion::cache;
    let label = cold_label(app);
    let _ = std::fs::remove_dir_all(dir);
    take_rows();
    let (base, c) = (meter::start_run(), cpu_secs());
    let (key, _) = cache::keygen_in::<K, Pads>(&dir.join("kg"), &label, cold_app::rows(app, K));
    let ms = (cpu_secs() - c) * 1e3;
    line(K, app, "keygen", ms, None, "ms");
    drop(take_rows());
    line(K, app, "mem.keygen_peak", mib(meter::run_peak() - base), None, "MiB");
    emit(&key, app, &label, dir);
    drop(key);
    let mut total = 0;
    for (name, bytes) in cache::read(&dir.join("key")).expect("the key directory").0.iter() {
        let role = match name.rsplit('.').next() {
            Some("morpsa") => "artifact",
            Some("morpsk") => "prover_key",
            _ => {
                let cart = morps_cart::CartFile::new(morps_cart::AlignedBytes::from_slice(bytes)).expect("a CART file");
                match cart.artifact().matrix(0).and_then(|m| m.name().map(str::to_owned)).as_deref() {
                    Ok(n) if n.starts_with("sc.") => "sc_file",
                    Ok("level.system") => "level_system",
                    Ok(n) if n.starts_with("keccak.x_gather") => "unpack",
                    _ => "cart_rest",
                }
            }
        };
        total += bytes.len();
        line(K, app, &format!("bytes.{role}"), bytes.len() as f64, None, "B");
    }
    line(K, app, "bytes.filler_modelled", std::fs::metadata(dir.join("child0")).map_or(0, |m| m.len()) as f64, None, "B");
    line(K, app, "bytes.total", total as f64, Some(500_000.0), "B (warm column: the bound)");
    line(K, app, "loc.library", loc(std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))) as f64, None, "lines");
    let exe = std::env::current_exe().expect("this binary");
    let ok = std::process::Command::new(exe).args(["score-run", &K.to_string(), app, &dir.to_string_lossy(), &reps.to_string()]).status().expect("score-run");
    assert!(ok.success(), "score-run failed");
}

/// The library's lines under `root` (the rule at [`score`]).
fn loc(root: &std::path::Path) -> usize {
    fn walk(d: &std::path::Path, n: &mut usize) {
        for e in std::fs::read_dir(d).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, n);
            } else if p.extension().is_some_and(|x| x == "rs") && p.file_name().is_some_and(|f| f != "tests.rs") {
                let s = std::fs::read_to_string(&p).unwrap_or_default();
                // A `#[cfg(test)]` module is skipped to its closing brace (a `mod x;` is one line).
                let (mut lines, mut test, mut depth) = (s.lines().peekable(), false, 0i64);
                while let Some(l) = lines.next() {
                    let next_is_mod = lines.peek().is_some_and(|m| m.trim_start().trim_start_matches("pub ").starts_with("mod "));
                    if depth == 0 && !test && l.trim() == "#[cfg(test)]" && next_is_mod {
                        test = true;
                    } else if test {
                        depth += l.matches('{').count() as i64 - l.matches('}').count() as i64;
                        test = depth > 0;
                    } else {
                        *n += 1;
                    }
                }
            }
        }
    }
    let mut n = 0;
    for e in std::fs::read_dir(root).expect("the workspace").flatten().filter(|e| e.file_name().to_string_lossy().starts_with("morps-")) {
        walk(&e.path().join("src"), &mut n);
    }
    n
}

/// **`score-run K APP DIR REPS`**, a fresh process: the files read, a setup
/// and a proof over the children's files (cold), `REPS` more setups and
/// then `REPS` proofs over the last (warm), each split by its marks.
fn score_run<const K: usize>(app: &str, dir: &std::path::Path, reps: usize) {
    use morps_snark::recursion::{cache, setup::ProverSetup};
    let label = cold_label(app);
    let c = cpu_secs();
    let files = cache::read(&dir.join("key")).expect("the key directory reads");
    let children: Vec<Vec<u8>> = (0..K).map(|i| std::fs::read(dir.join(format!("child{i}"))).expect("a child reads")).collect();
    line(K, app, "setup.read_files", (cpu_secs() - c) * 1e3, None, "ms");
    let art = cache::held_parts(&files).expect("the directory's artifact");
    let (step, proofs) = (cold_app::next(app), std::array::from_fn::<_, K, _>(|i| Some(children[i].as_slice())));
    let seed = || morps_hash::prg::ProverSeed::pinned(0).child("cold.prove", 0);
    let (mut setups, mut runs) = (Vec::new(), Vec::new());
    let mut setup = None;
    for i in 0..=reps {
        take_rows();
        let (base, blocks, c) = (meter::start_run(), meter::blocks(), cpu_secs());
        let s = ProverSetup::<K>::new(art, &files, &label).expect("the setup");
        setups.push(((cpu_secs() - c) * 1e3, by_name(&take_rows())));
        if i == 0 {
            line(K, app, "mem.setup_kept", mib(meter::live() - base), None, "MiB");
            line(K, app, "mem.setup_peak", mib(meter::run_peak() - base), None, "MiB");
            line(K, app, "objects.setup_kept_blocks", (meter::blocks() - blocks) as f64, None, "allocations");
        }
        if i == 0 || i == reps {
            for _ in 0..if i == 0 { 1 } else { reps } {
                let (base, c) = (meter::start_run(), cpu_secs());
                drop(s.prove_step_file(proofs, &step, seed()).expect("the proof"));
                runs.push(((cpu_secs() - c) * 1e3, take_rows()));
                if runs.len() == 1 {
                    line(K, app, "mem.prove_peak", mib(meter::run_peak() - base), None, "MiB");
                }
            }
        }
        setup = Some(s);
    }
    drop(setup);
    let warm = |v: Vec<f64>| (reps > 0).then(|| median(v[1..].to_vec()));
    line(K, app, "setup.total", setups[0].0, warm(setups.iter().map(|s| s.0).collect()), "ms");
    let named: f64 = SETUP
        .iter()
        .map(|(n, marks)| {
            let of = |s: &std::collections::BTreeMap<&str, f64>| marks.iter().filter_map(|m| s.get(m)).sum::<f64>();
            line(K, app, n, of(&setups[0].1), warm(setups.iter().map(|s| of(&s.1)).collect()), "ms");
            of(&setups[0].1)
        })
        .sum();
    line(K, app, "setup.other", setups[0].0 - named, None, "ms");
    let split: Vec<_> = runs.iter().map(|(ms, rows)| (*ms, proof_parts(rows))).collect();
    line(K, app, "proof.total", split[0].0, warm(split.iter().map(|s| s.0).collect()), "ms");
    for (j, (n, ms)) in split[0].1.0.iter().enumerate() {
        line(K, app, n, *ms, warm(split.iter().map(|s| s.1.0[j].1).collect()), "ms");
    }
    for (n, ms) in &split[0].1.1 {
        let w = split.iter().map(|s| s.1.1.iter().find(|x| x.0 == *n).map_or(0.0, |x| x.1)).collect();
        line(K, app, &format!("indep.{n}"), *ms, warm(w), "ms");
    }
}

/// **`cold run K APP DIR`, the cold start end to end**, in a fresh
/// process: the key directory and the children's files read, the setup
/// built from them ([`ProverSetup::new`]), the proof made over the files
/// (`ProverSetup::prove_step_file`), written to `DIR/proof`. Each stage's peak and end
/// in absolute live heap (MiB), its wall and CPU; then the prove's phases.
fn cold_run<const K: usize>(app: &str, dir: &std::path::Path) {
    use morps_snark::recursion::cache;
    use morps_snark::recursion::setup::ProverSetup;
    let label = cold_label(app);
    let start = meter::start_run();
    let (t_all, c_all) = (Instant::now(), cpu_secs());
    let mut stages: Vec<(&str, usize, usize, f64, f64)> = Vec::new();
    let mut stage = |name: &'static str, t: Instant, c: f64| {
        stages.push((name, meter::run_peak(), meter::live(), t.elapsed().as_secs_f64(), cpu_secs() - c));
        meter::start_run();
    };
    let (t, c) = (Instant::now(), cpu_secs());
    let files = cache::read(&dir.join("key")).expect("the key directory reads");
    let children: Vec<Vec<u8>> = (0..K).map(|i| std::fs::read(dir.join(format!("child{i}"))).expect("a child reads")).collect();
    stage("read files", t, c);
    let (t, c) = (Instant::now(), cpu_secs());
    let setup = {
        let art = cache::held_parts(&files).expect("the directory's artifact");
        // `COLD_SETUP_REPS=N`: the setup built N more times first, for a sampler.
        for _ in 0..std::env::var("COLD_SETUP_REPS").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(0) {
            drop(ProverSetup::<K>::new(art, &files, &label).expect("the setup"));
        }
        ProverSetup::<K>::new(art, &files, &label).expect("the setup")
    };
    drop(files);
    stage("setup (ProverSetup::new)", t, c);
    let setup_rows = take_rows();
    println!("  setup's marks: name, wall s, cpu s, peak MiB, end MiB");
    for r in &setup_rows {
        println!("    {:<36} {:>9.5} {:>9.5} {:>8.2} {:>8.2}", r.name, r.secs, r.cpu, mib(r.peak.saturating_sub(start)), mib(r.end.saturating_sub(start)));
    }
    let (t, c) = (Instant::now(), cpu_secs());
    let step = cold_app::next(app);
    let proofs: [Option<&[u8]>; K] = std::array::from_fn(|i| Some(children[i].as_slice()));
    // `COLD_PROVE_REPS=N`: N more proofs first, for a sampler.
    for _ in 0..std::env::var("COLD_PROVE_REPS").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(0) {
        drop(setup.prove_step_file(proofs, &step, morps_hash::prg::ProverSeed::pinned(0).child("cold.prove", 0)).expect("the cold proof"));
    }
    let bytes = setup.prove_step_file(proofs, &step, morps_hash::prg::ProverSeed::pinned(0).child("cold.prove", 0)).expect("the cold proof");
    stage("prove_step_file", t, c);
    let rows = take_rows();
    let (wall, cpu) = (t_all.elapsed().as_secs_f64(), cpu_secs() - c_all);
    println!();
    println!("=== cold start K={K} app={app}: {wall:.3} s wall, {cpu:.3} s cpu, proof {} bytes ===", bytes.len());
    println!("  {:<28} {:>9} {:>9} {:>8} {:>8}", "stage", "peak MiB", "end MiB", "wall s", "cpu s");
    for (n, pk, end, w, c) in &stages {
        println!("  {n:<28} {:>9.2} {:>9.2} {w:>8.4} {c:>8.4}", mib(pk.saturating_sub(start)), mib(end.saturating_sub(start)));
    }
    let peak = stages.iter().map(|s| s.1).max().unwrap_or(0);
    println!();
    proof_table(&rows);
    if let (Some(a), Some(b)) = (rows.iter().position(|r| r.name == "fixed_point.prove"), rows.iter().position(|r| r.name == "fixed_point.proved")) {
        coarse(&rows[a + 1..b], rows[a].end);
    }
    if std::env::var("MEM_PHASES_ALL").is_ok() {
        report(&rows, start, wall, cpu, 0, &format!("cold K={K} app={app}"));
    }
    let digest: String = morps_core::artifact::Hashed::of(&bytes).hash().iter().map(|b| format!("{b:02x}")).collect();
    println!("RESULT cold K={K} app={app} peak_mib={:.2} wall={wall:.4} cpu={cpu:.4} proof_bytes={} proof_digest={digest}", mib(peak - start), bytes.len());
    std::fs::write(dir.join("proof"), &bytes).expect("the cold proof writes");
}

/// Every mode runs on a thread of one rayon pool of the default size
/// (`RAYON_NUM_THREADS`): the prover's parallel regions then start on a
/// worker of their pool rather than each wake one from outside it, and a
/// sampler sees one stack. `MEM_PHASES_NOINSTALL=1` runs on the main thread
/// instead, as a caller outside the pool would.
fn main() {
    if std::env::var("MEM_PHASES_NOINSTALL").is_ok() {
        return run_main();
    }
    rayon::ThreadPoolBuilder::new().build().expect("a pool").install(run_main)
}

/// [`main`]'s modes.
fn run_main() {
    if std::env::var("MEM_PHASES_NOCOUNT").is_ok() {
        meter::stop_counting();
    }
    morps_core::probe::install(|label| {
        meter::on_mark(label);
    });
    println!("threads: {} (RAYON_NUM_THREADS to change); allocator: counting wrapper over dlmalloc", rayon::current_num_threads());
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("chain") => {
            let nu: usize = args.get(1).and_then(|s| s.parse().ok()).expect("chain NU");
            run_chain(nu);
        }
        Some("level") => {
            let reps: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1);
            match args.get(1).map(String::as_str) {
                Some("1") => run_proof::<1>(reps),
                Some("2") => run_proof::<2>(reps),
                other => panic!("level 1|2 [REPS], not {other:?}"),
            }
        }
        Some("loop") => {
            let reps: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(30);
            run_loop(reps);
        }
        Some("pads") => {
            let reps: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(20);
            run_pads(reps);
        }
        Some("vsetup") => match args.get(1).map(String::as_str) {
            Some("1") => run_vsetup::<1>(),
            Some("2") => run_vsetup::<2>(),
            other => panic!("vsetup 1|2, not {other:?}"),
        },
        Some("setup") => match args.get(1).map(String::as_str) {
            Some("1") => run_setup::<1>(),
            Some("2") => run_setup::<2>(),
            other => panic!("setup 1|2, not {other:?}"),
        },
        Some("cold") => {
            let get = |i: usize| args.get(i).unwrap_or_else(|| panic!("cold emit|run K APP DIR"));
            let (k, app, dir) = (get(2).as_str(), get(3).as_str(), std::path::Path::new(get(4)));
            match (get(1).as_str(), k) {
                ("emit", "1") => cold_emit::<1>(app, dir),
                ("emit", "2") => cold_emit::<2>(app, dir),
                ("run", "1") => cold_run::<1>(app, dir),
                ("run", "2") => cold_run::<2>(app, dir),
                other => panic!("cold emit|run 1|2 APP DIR, not {other:?}"),
            }
        }
        Some(mode @ ("score" | "score-run")) => {
            let get = |i: usize| args.get(i).unwrap_or_else(|| panic!("score|score-run K APP DIR [REPS]"));
            let (dir, reps) = (std::path::Path::new(get(3)), args.get(4).and_then(|s| s.parse().ok()).unwrap_or(5));
            match (mode, get(1).as_str()) {
                ("score", "1") => score::<1>(get(2), dir, reps),
                ("score", "2") => score::<2>(get(2), dir, reps),
                ("score-run", "1") => score_run::<1>(get(2), dir, reps),
                ("score-run", "2") => score_run::<2>(get(2), dir, reps),
                other => panic!("score|score-run 1|2 APP DIR [REPS], not {other:?}"),
            }
        }
        Some("fixed") => match args.get(1).map(String::as_str) {
            Some("1") => run_fixed::<1>(),
            Some("2") => run_fixed::<2>(),
            other => panic!("fixed 1|2, not {other:?}"),
        },
        None => {
            let before = meter::live();
            let w = deployed_workload();
            let workload = meter::live() - before;
            run(&w, workload);
        }
        Some(other) => {
            panic!("chain NU | level K [REPS] | fixed K | setup K | vsetup K | loop REPS [WIDTH] | cold emit|run K APP DIR, or no argument, not {other:?}")
        }
    }
    let rss = peak_rss();
    println!();
    println!("process peak RSS: {:.2} GiB ({rss} bytes)", rss as f64 / (1024.0 * 1024.0 * 1024.0));
}
