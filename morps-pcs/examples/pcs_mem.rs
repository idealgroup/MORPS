//! **Where the PCS's memory goes**, phase by phase, over a sweep of
//! witness sizes (`docs/pcs-interface.md` §7).
//!
//! One `Hiding` commitment and one opening on a test caller's transcript
//! through the public API ([`ZkPcs::commit`], [`ZkPcs::open`],
//! [`ZkPcs::verify`]), the shape searched by [`ZkShape::search_for`] at rate
//! `1/2^4` and built as a deployed level's is, over the deployed claim mix:
//! one rank-1 point claim with a pad cell beside it, then a few field rows.
//! The phases are the `morps_core::probe` marks (`pcs.commit.*`,
//! `pcs.open.*`, and this binary's `ex.*`); per phase it prints the live-heap
//! high-water mark, the live bytes at its end, what it kept, and wall and CPU
//! time. Measurement only: no mark changes a transcript, a wire or a claim.
//!
//!   cargo run --release -p morps-pcs --example pcs_mem              # the sweep
//!   cargo run --release -p morps-pcs --example pcs_mem -- 24        # one log₂ bits

#![allow(clippy::disallowed_methods, reason = "a test/example/bench crate: the truncating zip is allowed (clippy.toml)")]

use std::time::Instant;

use morps_core::F128;
use morps_core::cs::Pcs as _;
use morps_core::cs::Witness;
use morps_core::cs::lift_batch;
use morps_core::cs::{CellShape, Constraint};
use morps_core::sym::Native;
use morps_core::testing::SplitMix;
use morps_core::testing::meter::{self, cpu_secs, mib, on_mark, take_rows};
use morps_pcs::testing::{opening_prover, opening_verifier};
use morps_pcs::{SearchOpts, ZkPcs, ZkShape};

#[global_allocator]
static ALLOC: meter::Counting = meter::Counting;

// ------------------------------------------------------------------ run

/// Field-valued slots the synthetic level commits (the deployed census
/// starts at 4,096).
const N_SLOTS: usize = 4096;
/// Field rows beside the rank-1 claim, and the `L`-row cells each names.
const FIELD_ROWS: usize = 8;
const CELLS_PER_ROW: usize = 256;

fn run(log_bits: usize) {
    let wit = Witness::new(1usize << log_bits, 128).with_slots(N_SLOTS);
    let opts = SearchOpts { rate0: Some(4), ..Default::default() };
    let shape = ZkShape::search_for(&wit, &opts).expect("the shape");
    let pcs = ZkPcs::build(&shape.pcs_shape()).expect("the pcs");
    let grid = pcs.grid();
    let l = pcs.layout().clone();

    // The caller's packed words: random bits on the committed P-rows,
    // zeros on the box's virtual rows, random field elements on the
    // L-rows.
    let mut rng = SplitMix(0x9C5 ^ (128 << 8) ^ log_bits as u64);
    let mut packed = vec![F128::ZERO; pcs.grid().packed_len()];
    let row_words = grid.wit_cols();
    let committed_p = grid.committed;
    for w in packed[..committed_p * row_words].iter_mut() {
        *w = rng.f128();
    }
    let l_base = grid.p_rows * row_words;
    for w in packed[l_base..].iter_mut() {
        *w = rng.f128();
    }

    // The batch: one rank-1 point claim over the P-rows (the row
    // point's top coordinates zero, so the L-rows carry no bit weight),
    // one field cell beside it, then the field rows.
    let n_pt = grid.log_wit_cols + grid.log_row_cube();
    let live_rows = grid.p_rows.trailing_zeros() as usize;
    let point: Vec<F128> = (0..n_pt).map(|k| if k < grid.log_wit_cols + live_rows { rng.f128() } else { F128::ZERO }).collect();
    let intra: Vec<F128> = (0..morps_field::LOG_PACKING).map(|_| rng.f128()).collect();
    let l_cell0 = grid.p_rows * grid.wit_cols();
    let l_cells = grid.l_rows * grid.wit_cols();
    let pick = |rng: &mut SplitMix| l_cell0 + (rng.word() as usize % l_cells);
    let mut batch = vec![Constraint::masked(point, morps_field::eq_table(&intra), &[(pick(&mut rng), rng.f128())], F128::ZERO, &grid).expect("the claim")];
    for _ in 0..FIELD_ROWS {
        let cells = (0..CELLS_PER_ROW).map(|_| (pick(&mut rng), CellShape::Field, rng.f128())).collect();
        batch.push(Constraint { rank1: None, cells, value: F128::ZERO, tensors: Vec::new() });
    }
    let values = morps_core::cs::evaluate(&grid, &packed, &batch).expect("the values");
    for (c, v) in batch.iter_mut().zip(values) {
        c.value = v;
    }

    // ------------------------------------------------ measured
    let base = meter::start_run();
    let (t0, c0) = (Instant::now(), cpu_secs());
    on_mark("ex.enter");
    let (cmt, pd) = pcs.commit(&packed, morps_hash::prg::ProverSeed::pinned(rng.word()));
    on_mark("ex.committed");
    let t_commit = (t0.elapsed().as_secs_f64(), cpu_secs() - c0);
    let (t1, c1) = (Instant::now(), cpu_secs());
    let (mut tp, sampled) = opening_prover(&pcs, b"pcs-mem", &cmt, &pd, &batch);
    let start = tp.log().len();
    on_mark("ex.statement");
    let opened = pcs.open(&pd, &sampled, &batch, &[], &mut tp);
    on_mark("ex.opened");
    let t_open = (t1.elapsed().as_secs_f64(), cpu_secs() - c1);
    drop(pd);
    on_mark("ex.dropped");
    let rows = take_rows();
    let run_peak = meter::run_peak();

    let (t2, c2) = (Instant::now(), cpu_secs());
    let (mut tv, cap) = opening_verifier(&pcs, b"pcs-mem", Native, tp.log(), &batch).expect("the cap");
    pcs.verify(&cap, &lift_batch(&batch, &tv), &opened, &mut tv).expect("the opening verifies");
    let t_verify = (t2.elapsed().as_secs_f64(), cpu_secs() - c2);

    // ------------------------------------------------ report
    // The commit's chunk and tile group (`ligero::commit::Chunks`,
    // `GROUP_ROWS = 4·TILE_ROWS`, a remainder under a tile joining the
    // last group; the module is crate-private): a chunk is one coset
    // block, `2^{d−s}` positions, or `2^12` if that is more.
    let group = 64 + 15usize;
    let n = l.n_rows;
    let k = l.msg_len();
    let cw = l.codeword_len();
    let skip = (cw / k).ilog2() as usize;
    let chunk = cw >> skip.min(l.log_domain.saturating_sub(12));
    println!("[LeafHasher {} B]", std::mem::size_of::<morps_hash::merkle::LeafHasher>());
    println!(
        "N=2^{log_bits} bits: region {}x{} P-rows (box 2^{}x2^{}), {} L-rows; \
         committed rows R={n} (nu={}), K={k} (wit_cols {}), cube_cols {}, domain 2^{} ({cw}), \
         {} queries, query grind {} (requested {}), cap 2^{}",
        shape.grid.committed,
        shape.grid.wit_cols(),
        shape.grid.p_rows.trailing_zeros(),
        shape.grid.log_wit_cols,
        shape.grid.l_rows,
        l.nu(),
        l.wit_cols,
        l.cube_cols(),
        l.log_domain,
        pcs.n_queries(),
        shape.query_grind,
        shape.grind,
        l.cap_depth(pcs.n_queries()),
    );
    let f = 16usize;
    let named = [
        ("packed (caller)", pcs.grid().packed_len() * f),
        ("cells         R·K·16", n * f * k),
        ("leaf hashers  chunk·H", chunk * std::mem::size_of::<morps_hash::merkle::LeafHasher>()),
        // At most: the encoder's buffer fits the widest group.
        ("tile groups   chunk·≤79·16", group.min(n) * f * chunk),
        ("salts, leaves chunk·48", chunk * 48),
        // Held from 3 levels above the leaves, or the cap
        // (`ligero::commit::UNHELD_LEVELS`).
        ("tree          (2^{d-2}-1)·32", (2 * (cw >> 3.min(l.log_domain - l.cap_depth(pcs.n_queries()))) - 1) * 32),
        ("res. table    cube_cols·R", l.cube_cols() * n * f),
        // Gathered after the cell rounds, folded twice, beside the
        // compacted weights (`ligero::protocol::open::CELL_ROUNDS`).
        ("f_tab, w_tab  2·cols·2^{ν−2}", 2 * l.cube_cols() * (n.next_power_of_two() >> 2).max(1) * f),
    ];
    for (name, b) in named {
        println!("    {name:<30} {:>10.2} MiB", mib(b));
    }
    println!("  {:<20} {:>10} {:>10} {:>10} {:>9} {:>9}", "phase", "peak MiB", "end MiB", "kept MiB", "wall ms", "cpu ms");
    let mut prev = base;
    for r in &rows {
        println!(
            "  {:<20} {:>10.2} {:>10.2} {:>+10.2} {:>9.1} {:>9.1}",
            r.name,
            mib(r.peak - base.min(r.peak)),
            mib(r.end.saturating_sub(base)),
            (r.end as f64 - prev as f64) / (1024.0 * 1024.0),
            r.secs * 1e3,
            r.cpu * 1e3
        );
        prev = r.end;
    }
    println!(
        "  run peak {:.2} MiB above a {:.2} MiB base (the packed witness and the batch); \
         commit {:.0} ms wall / {:.0} ms cpu, open {:.0} / {:.0}, verify {:.1} / {:.1}; proof {} bytes",
        mib(run_peak - base),
        mib(base),
        t_commit.0 * 1e3,
        t_commit.1 * 1e3,
        t_open.0 * 1e3,
        t_open.1 * 1e3,
        t_verify.0 * 1e3,
        t_verify.1 * 1e3,
        pcs.proof_of(&tp.log()[start..], &opened).expect("the opening decodes").size_bytes()
    );
    println!();
}

/// On a thread of one rayon pool, so the prover's parallel regions start
/// on a worker of their pool rather than wake one from outside it.
fn main() {
    rayon::ThreadPoolBuilder::new().build().expect("a pool").install(run_main)
}

/// [`main`]'s sweep.
fn run_main() {
    morps_core::probe::install(on_mark);
    let args: Vec<usize> = std::env::args().skip(1).map(|a| a.parse().expect("usize")).collect();
    match args.as_slice() {
        [m] => run(*m),
        [] => {
            for m in [20usize, 22, 24, 26] {
                run(m);
            }
        }
        _ => panic!("usage: pcs_mem [log2_bits]"),
    }
}
