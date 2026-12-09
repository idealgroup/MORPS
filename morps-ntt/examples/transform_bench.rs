//! **The forward transform's time by size, lanes and threads**, µs a call
//! (median of runs): one row on its own, rows interleaved, and the
//! commit's own calls (a `2^12`-position coset block of a `2^16` codeword
//! from layer 5, at the lane counts its row tiles take).
//!
//! ```text
//! cargo run --release -p morps-ntt --example transform_bench
//! ```

use std::hint::black_box;
use std::time::Instant;

use morps_field::{F128, testing::SplitMix};
use morps_ntt::{AdditiveNttF128, Block};

fn median_us(data: &mut [F128], mut f: impl FnMut(&mut [F128])) -> f64 {
    f(data);
    let t0 = Instant::now();
    f(data);
    let once = t0.elapsed().as_secs_f64();
    let reps = ((0.15 / once.max(1e-7)) as usize).clamp(11, 4001);
    let mut v: Vec<f64> = (0..reps)
        .map(|_| {
            let t0 = Instant::now();
            f(black_box(&mut *data));
            t0.elapsed().as_secs_f64() * 1e6
        })
        .collect();
    v.sort_by(f64::total_cmp);
    v[reps / 2]
}

fn main() {
    let pools = [1usize, rayon::current_num_threads()].map(|n| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap());
    let mut rng = SplitMix(7);
    println!("case\tlog_d\tlanes\tthreads\tus");
    for pool in &pools {
        let threads = pool.current_num_threads();
        pool.install(|| {
            for log_d in 8..=20usize {
                let ntt = AdditiveNttF128::standard_coset(log_d);
                for lanes in [1usize, 2, 4, 16] {
                    if lanes > 1 && log_d > 16 {
                        continue;
                    }
                    let mut data = rng.point(lanes << log_d);
                    if lanes == 1 {
                        let t = median_us(&mut data, |d| ntt.forward_transform(d));
                        println!("single\t{log_d}\t1\t{threads}\t{t:.2}");
                        let sub = AdditiveNttF128::standard(log_d);
                        let t = median_us(&mut data, |d| sub.forward_transform(d));
                        println!("single_subspace\t{log_d}\t1\t{threads}\t{t:.2}");
                    }
                    let t = median_us(&mut data, |d| ntt.forward_transform_interleaved_block_from_layer(d, lanes, Block::WHOLE, 0));
                    println!("interleaved\t{log_d}\t{lanes}\t{threads}\t{t:.2}");
                }
            }
            let ntt = AdditiveNttF128::standard_coset(16);
            for (layer, lanes) in [(4usize, 1usize), (4, 2), (4, 4), (4, 16), (3, 16)] {
                let at = Block { layer, index: 1 };
                let mut data = rng.point(lanes << (16 - layer));
                let t = median_us(&mut data, |d| ntt.forward_transform_interleaved_block_from_layer(d, lanes, at, 5));
                println!("commit_L{layer}\t{}\t{lanes}\t{threads}\t{t:.2}", 16 - layer);
            }
        });
    }
}
