//! The tests of the walk behind [`super::Accessor::eval`] and
//! [`super::Accessor::eval_pair`], which is `morps-cart`'s
//! (`morps_cart::affine`), run here through the accessor.

#[cfg(test)]
mod tests {
    use crate::keccak::region::Accessor;
    use crate::keccak::region::tests::field;
    use crate::keccak::region::{fixtures, shift};
    use morps_cart::affine::Field;
    use morps_cart::affine::{self, Affine};
    use morps_cart::format::validate::MAX_AFFINE_LIVE;
    use morps_core::F128;
    use morps_core::mle::{eq_points, eval_mle};
    use morps_core::sym::{Counted, Counting};
    use morps_core::testing::SplitMix;
    use morps_field::eq_table;

    /// The most states the pair's walk holds at a step.
    fn live(a: &Accessor, b: &Accessor) -> usize {
        affine::live(&Affine::Pair((**a).clone(), (**b).clone())).expect("inside the walk's bounds")
    }

    /// The most states the accessor's walk holds at a step.
    fn states(a: &Accessor) -> usize {
        affine::live(&Affine::Map((**a).clone())).expect("inside the walk's bounds")
    }

    // ------------------------------------------------------- the pair

    /// The pair form by brute force, `Σ_{x in the box} eqA[idx_self(x)] ·
    /// eqB[idx_other(x)]`, over the two accessors' `cells()` walked together.
    fn brute_pair(a: &Accessor, b: &Accessor, ra: &[F128], rb: &[F128]) -> F128 {
        let (eqa, eqb) = (eq_table(ra), eq_table(rb));
        a.cells().zip(b.cells()).fold(F128::ZERO, |acc, ((la, fa), (lb, fb))| {
            assert_eq!(la, lb, "the two accessors walk the same box");
            acc + eqa[fa] * eqb[fb]
        })
    }

    /// The closed form against brute force, at a pseudorandom pair of
    /// points. The one assertion every pair case makes.
    fn pair_agrees(a: &Accessor, b: &Accessor, seed: u64) {
        let mut rng = SplitMix(seed);
        let ra = rng.point(a.bits);
        let rb = rng.point(b.bits);
        assert_eq!(a.eval_pair(b, &ra, &rb), brute_pair(a, b, &ra, &rb), "{a:?} / {b:?}");
        // And it is symmetric in the obvious way: swapping the two
        // accessors swaps the two points.
        assert_eq!(b.eval_pair(a, &rb, &ra), brute_pair(a, b, &ra, &rb));
    }

    /// The pair form against brute force over a sweep of shapes — the
    /// same shapes [`a_sweep_of_shapes_agrees_with_brute_force`] builds,
    /// taken twice at two offsets that both fit.
    #[test]
    fn eval_pair_agrees_with_brute_force_over_a_sweep() {
        let mut rng = SplitMix(0x5A12ED);
        let (mut tried, mut built) = (0usize, 0usize);
        while tried < 1200 && built < 60 {
            tried += 1;
            let bits = 6 + (rng.word() % 5) as usize;
            let nf = 1 + (rng.word() % 3) as usize;
            // Strides stay modest here: the joint state space is the
            // PRODUCT of the two carry bounds, so it grows as the square
            // of what a single `eval` pays for the same shape.
            let fields: Vec<Field> = (0..nf)
                .map(|_| {
                    let lg = 1 + (rng.word() % 4) as usize;
                    let extent = 1 + (rng.word() % (1 << lg)) as usize;
                    let lo = (rng.word() % extent as u64) as usize;
                    let stride = 1 + (rng.word() % 12) as usize;
                    Field::range(lg, lo, extent, stride)
                })
                .collect();
            // Both offsets must leave room for the box's top corner.
            let span: usize = fields.iter().map(|f| f.stride * (f.extent - 1)).sum();
            if span + 2 > 1usize << bits {
                continue;
            }
            let room = (1usize << bits) - span;
            let oa = (rng.word() as usize) % room;
            let ob = (oa + 1 + (rng.word() as usize) % (room - 1)) % room;
            let (Ok(a), Ok(b)) = (Accessor::new(bits, oa, fields.clone()), Accessor::new(bits, ob, fields)) else {
                continue;
            };
            built += 1;
            pair_agrees(&a, &b, rng.word());
        }
        assert!(built > 30, "the sweep built only {built} pairs");
    }

    /// The pair form on the pairs it exists for: the hash layout's own
    /// successor maps ([`super::shift::successor_pairs`]), against brute
    /// force, with the joint state count printed. Run with
    /// `cargo test -p morps-iop region -- --nocapture`.
    #[test]
    fn eval_pair_on_the_successor_pairs() {
        let layout = fixtures::duplex_layout();
        let pairs = shift::successor_pairs(&layout);
        assert!(!pairs.is_empty(), "the small layout has no class with a shift");
        for (i, (src, dst)) in pairs.iter().enumerate() {
            pair_agrees(src, dst, 0x5CC1_u64.wrapping_add(i as u64));
            println!("successor pair {i}: offsets {} → {}, {} bits, {} states", src.offset, dst.offset, src.bits, live(src, dst));
        }
    }

    /// One offset twice is the diagonal, `M[idx(x)][idx(x)] = 1`, answered
    /// like any other pair.
    #[test]
    fn eval_pair_on_one_offset_twice() {
        // Dyadic, then ragged with a misaligned offset, so the diagonal
        // is exercised with carries and comparators both.
        let a = Accessor::new(8, 0, vec![field(3, 8, 1)]).unwrap();
        pair_agrees(&a, &a.clone(), 0xD1A6);
        let b = Accessor::new(9, 37, vec![field(4, 9, 1), field(3, 5, 17)]).unwrap();
        pair_agrees(&b, &b.clone(), 0xD1A7);
    }

    /// The pair form's refusal: the two sides must share a box.
    #[test]
    fn eval_pair_rejects() {
        let a = Accessor::new(8, 0, vec![field(3, 8, 1)]).unwrap();
        let extent = Accessor::new(8, 1, vec![field(3, 7, 1)]).unwrap();
        let lo = Accessor::new(8, 1, vec![Field::range(3, 1, 8, 1)]).unwrap();
        let count = Accessor::new(8, 1, vec![field(3, 8, 1), field(1, 2, 8)]).unwrap();
        let r = vec![F128::ZERO; 8];
        for b in [&extent, &lo, &count] {
            let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                a.eval_pair(b, &r, &r);
            }))
            .unwrap_err();
            let msg = err.downcast_ref::<String>().cloned().unwrap_or_else(|| err.downcast_ref::<&str>().map_or_else(String::new, |s| (*s).to_string()));
            assert!(msg.contains("must share a box"), "{msg}");
            assert!(msg.contains("stride, offset and bits may differ"), "{msg}");
        }
        // Different widths and strides over one box are a pair.
        let wide = Accessor::new(9, 3, vec![field(3, 8, 5)]).unwrap();
        pair_agrees(&a, &wide, 0x71DE);
    }

    // ------------------------------------------------ two maps, one box

    /// [`brute_pair`] without the two `eq` tables: `eq(r, idx)` bit by
    /// bit per cell, for the boxes whose index spaces are too wide to
    /// tabulate.
    fn brute_pair_sparse(a: &Accessor, b: &Accessor, ra: &[F128], rb: &[F128]) -> F128 {
        let eq_at = |r: &[F128], idx: usize| morps_core::mle::eq_at(r, idx as u64);
        a.cells().zip(b.cells()).fold(F128::ZERO, |acc, ((la, fa), (lb, fb))| {
            assert_eq!(la, lb, "the two accessors walk the same box");
            acc + eq_at(ra, fa) * eq_at(rb, fb)
        })
    }

    /// One side of a pair over a box given as `(lg, lo, extent)` per
    /// field: its width, offset and strides.
    type Side<'a> = (usize, usize, &'a [usize]);

    /// Build `(row, col)` over one box, a stride per side.
    fn two_maps(box_: &[(usize, usize, usize)], row: Side, col: Side) -> (Accessor, Accessor) {
        let side = |(bits, off, strides): Side| {
            let fields = box_.iter().zip(strides).map(|(&(lg, lo, extent), &s)| Field::range(lg, lo, extent, s)).collect();
            Accessor::new(bits, off, fields).unwrap()
        };
        (side(row), side(col))
    }

    /// `docs/hash-layout.md` §8.4 scaled down: a lane of 4 bits, a 5 × 5 grid
    /// of lanes, 3 real hashes of 4 padded, 2 later blocks — row strides
    /// `1, 4, 32, 256, 1024` against column strides `1, 4, 20, 100, 300`,
    /// ragged at 5 and 3, with row offsets that put a block's base inside the
    /// block field's bits; and the block-0 pieces with their ragged lane rows.
    #[test]
    fn eval_pair_on_the_dense_pieces_scaled_down() {
        let (lane, hashes, real) = (4usize, 4usize, 3usize);
        let grid = 8 * 8 * lane; // one padded instance
        let cells = 25 * lane; // one dense instance
        // Later blocks: z, x, y, h, j − 1.
        let later = [(2, 0, 4), (3, 0, 5), (3, 0, 5), (2, 0, real), (1, 0, 2)];
        let row_s = [1, lane, 8 * lane, grid, grid * hashes];
        let col_s = [1, lane, 5 * lane, cells, cells * real];
        let mut seed = 0xD5_0000u64;
        for &(row_off, col_off) in
            &[(grid * hashes, 0), (grid * hashes, 7 * lane * real), (grid * hashes * 5, 3 * lane), (grid * hashes * 3 + grid, 11), (0, cells * real)]
        {
            let (row, col) = two_maps(&later, (13, row_off, &row_s), (12, col_off, &col_s));
            seed += 1;
            pair_agrees(&row, &col, seed);
            println!("scaled §5 later blocks: row offset {row_off}, col offset {col_off}: {} states", live(&row, &col));
        }
        // Block 0 at `L` live lanes: full lane rows, then the partial one.
        for l in [3usize, 5, 7, 9, 13] {
            let (full, part) = (l / 5, l % 5);
            if full > 0 {
                let b = [(2, 0, 4), (3, 0, 5), (2, 0, full), (2, 0, real)];
                let (row, col) = two_maps(&b, (12, grid, &[1, lane, 8 * lane, grid]), (11, 5, &[1, lane, 5 * lane, lane * l]));
                seed += 1;
                pair_agrees(&row, &col, seed);
            }
            if part > 0 {
                let b = [(2, 0, 4), (3, 0, part), (2, 0, real)];
                let (row, col) = two_maps(&b, (12, grid + 8 * lane * full, &[1, lane, grid]), (11, 5 + 5 * lane * full, &[1, lane, lane * l]));
                seed += 1;
                pair_agrees(&row, &col, seed);
            }
        }
    }

    /// **Random affine pairs over one box**: each side its own strides
    /// (odd, dyadic, and dyadic times odd), offset and width, against
    /// brute force.
    #[test]
    fn eval_pair_with_two_maps_agrees_with_brute_force() {
        let mut rng = SplitMix(0x7_3A95);
        let (mut tried, mut built) = (0usize, 0usize);
        while tried < 4000 && built < 150 {
            tried += 1;
            let nf = 1 + (rng.word() % 3) as usize;
            let box_: Vec<(usize, usize, usize)> = (0..nf)
                .map(|_| {
                    let lg = 1 + (rng.word() % 3) as usize;
                    let extent = 1 + (rng.word() % (1 << lg)) as usize;
                    let lo = if rng.word().is_multiple_of(3) { (rng.word() % extent as u64) as usize } else { 0 };
                    (lg, lo, extent)
                })
                .collect();
            let side = |rng: &mut SplitMix| -> Option<Accessor> {
                let strides: Vec<usize> = (0..nf).map(|_| [1, 1, 1, 3, 5, 7, 9][(rng.word() % 7) as usize] << (rng.word() % 6)).collect();
                let span: usize = box_.iter().zip(&strides).map(|(&(_, _, e), &s)| s * (e - 1)).sum();
                let need = (usize::BITS - span.leading_zeros()) as usize;
                let bits = need.max(1) + (rng.word() % 3) as usize;
                let off = (rng.word() as usize) % ((1usize << bits) - span);
                let fields = box_.iter().zip(&strides).map(|(&(lg, lo, e), &s)| Field::range(lg, lo, e, s)).collect();
                Accessor::new(bits, off, fields).ok()
            };
            let (Some(a), Some(b)) = (side(&mut rng), side(&mut rng)) else {
                continue;
            };
            if a.bits > 11 || b.bits > 11 {
                continue;
            }
            built += 1;
            pair_agrees(&a, &b, rng.word());
        }
        assert!(built >= 150, "the sweep built only {built} pairs");
    }

    /// `docs/hash-layout.md` §8.4 at deployed size: `hashes = 1024` padded
    /// instances of 4096 cells on the row side, 1600-bit dense instances on
    /// the column side, the pieces' live states printed. The later-block
    /// piece with `j − 1` as a field and cut per block; one per-block piece
    /// checked against brute force. Run with `cargo test --release -p
    /// morps-iop --lib region -- --nocapture`.
    #[test]
    fn dense_pieces_at_deployed_size() {
        let hashes = 1024usize;
        let class_row = 4096 * hashes * 4; // a second class, aligned
        let class_col = 64 * 12_345; // lanes of the classes before it
        let (lg_h, l0) = (10, 9usize);
        for real in [1000usize, 1024, 999] {
            let block0 = 64 * l0 * real;
            let later = [(6, 0, 64), (3, 0, 5), (3, 0, 5), (lg_h, 0, real), (1, 0, 2)];
            let (row, col) = two_maps(
                &later,
                (26, class_row + 4096 * hashes, &[1, 64, 512, 4096, 4096 * hashes]),
                (24, class_col + block0, &[1, 64, 320, 1600, 1600 * real]),
            );
            let with_field = live(&row, &col);
            let mut per_block = Vec::new();
            for j in 1..3usize {
                let (row, col) = two_maps(
                    &later[..4],
                    (26, class_row + 4096 * hashes * j, &[1, 64, 512, 4096]),
                    (24, class_col + block0 + 1600 * real * (j - 1), &[1, 64, 320, 1600]),
                );
                per_block.push(live(&row, &col));
                if real == 1000 && j == 2 {
                    let mut rng = SplitMix(0xDE9);
                    let (rr, rc) = (rng.point(row.bits), rng.point(col.bits));
                    let want = brute_pair_sparse(&row, &col, &rr, &rc);
                    assert_eq!(row.eval_pair(&col, &rr, &rc), want);
                }
            }
            let full = [(6, 0, 64), (3, 0, 5), (1, 0, l0 / 5), (lg_h, 0, real)];
            let (row, col) = two_maps(&full, (26, class_row, &[1, 64, 512, 4096]), (24, class_col, &[1, 64, 320, 64 * l0]));
            let full_states = live(&row, &col);
            let part = [(6, 0, 64), (3, 0, l0 % 5), (lg_h, 0, real)];
            let (row, col) = two_maps(&part, (26, class_row + 512 * (l0 / 5), &[1, 64, 4096]), (24, class_col + 320 * (l0 / 5), &[1, 64, 64 * l0]));
            let part_states = live(&row, &col);
            println!(
                "§5 deployed, hashes {hashes}, real {real}, L0 {l0}: later blocks with a block \
                 field {with_field} states, per block {per_block:?}; block 0 full rows \
                 {full_states}, partial row {part_states}"
            );
            assert!(per_block.iter().all(|&s| s <= 1 << 10), "{per_block:?}");
            assert!(full_states <= 1 << 10 && part_states <= 1 << 10);
            assert!(with_field <= MAX_AFFINE_LIVE, "{with_field}");
        }
    }

    /// Case 9: a dyadic aligned accessor never carries, so the state
    /// vector is one entry — the doc's `n` factors and no sum.
    #[test]
    fn dyadic_accessor_has_one_state() {
        assert_eq!(states(&Accessor::new(6, 0, vec![field(3, 8, 1)]).unwrap()), 1);
        let windowed = Accessor::new(8, 128, vec![field(2, 4, 1), field(3, 8, 16)]).unwrap();
        assert_eq!(states(&windowed), 1);
    }

    /// `docs/hash-layout.md` §7.2's per-bit product, for an accessor
    /// with offset `q·2^{s+m}`, width `2^a`, stride `2^s`, length `2^m`.
    fn doc_form(n: usize, q: usize, a: usize, s: usize, m: usize, rho: &[F128], r: &[F128]) -> F128 {
        let mut acc = F128::ONE;
        for (k, &rk) in r.iter().enumerate().take(n) {
            acc *= if k < a {
                eq_points(&[rho[k]], &[rk])
            } else if k < s {
                F128::ONE + rk
            } else if k < s + m {
                eq_points(&[rho[a + (k - s)]], &[rk])
            } else if (q >> (k - s - m)) & 1 == 1 {
                rk
            } else {
                F128::ONE + rk
            };
        }
        acc
    }

    /// The product form of `docs/hash-layout.md` §7.2 is what the walk
    /// computes wherever it applies: dyadic strides, full extents, an aligned offset.
    #[test]
    fn doc_closed_form_matches() {
        for (seed, &(n, q, a, s, m)) in [(6, 0, 3, 3, 0), (6, 0, 3, 3, 3), (8, 1, 2, 4, 3), (7, 2, 1, 3, 2), (6, 5, 0, 0, 3)].iter().enumerate() {
            let fields = vec![field(a, 1 << a, 1), field(m, 1 << m, 1 << s)];
            let acc = Accessor::new(n, q << (s + m), fields).unwrap();
            assert_eq!(states(&acc), 1, "an aligned dyadic accessor never carries");
            let mut rng = SplitMix(seed as u64 + 100);
            let rho = rng.point(acc.local_bits());
            let r = rng.point(n);
            let want = doc_form(n, q, a, s, m, &rho, &r);
            assert_eq!(acc.eval(&rho, &r), want);
            assert_eq!(eval_mle(&acc.table(&rho), &r), want);
        }
    }

    fn muls(acc: &Accessor, seed: u64) -> (usize, F128) {
        let mut rng = SplitMix(seed);
        let rho: Vec<Counted> = rng.point(acc.local_bits()).into_iter().map(Counted).collect();
        let r: Vec<Counted> = rng.point(acc.bits).into_iter().map(Counted).collect();
        Counting::reset();
        let v = acc.eval(&rho, &r);
        (Counting::total(), v.0)
    }

    /// What the general form costs, printed for the record. Run with
    /// `cargo test -p morps-iop region -- --nocapture`.
    #[test]
    fn multiplication_count() {
        let cases = [
            ("case 1, one dyadic run", Accessor::new(6, 0, vec![field(3, 8, 1)]).unwrap()),
            ("case 4, 9q + d", Accessor::new(9, 0, vec![field(4, 9, 1), field(6, 45, 9)]).unwrap()),
            ("case 7, 45j + h", Accessor::new(9, 0, vec![field(6, 45, 1), field(3, 8, 45)]).unwrap()),
        ];
        for (name, acc) in &cases {
            let (n, value) = muls(acc, 11);
            println!("region::eval {name}: {n} multiplications, {} states, {} bits", states(acc), acc.bits);
            let mut rng = SplitMix(11);
            let rho = rng.point(acc.local_bits());
            let r = rng.point(acc.bits);
            assert_eq!(value, eval_mle(&acc.table(&rho), &r), "the counted run is the real one");
        }
    }
}
