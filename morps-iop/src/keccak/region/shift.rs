//! The shift's transpose, as data on a [`HashLayout`]
//! (`docs/hash-layout.md` §6): the successor map on the instance axis and
//! the number a verifier needs off it,
//!
//! ```text
//! σ_Y = Σ_h S̃ᵀ(r, h) · ⟨W, Y_h⟩,   S̃ᵀ(r, h) = eq(r, succ(h)) or 0
//! ```
//!
//! (the transpose: summing `eq(r, inst)` over the instances whose
//! predecessor is `h` leaves `eq(r, succ(h))`). `successor_eval` is its
//! extension in the second argument, closed form and generic over the
//! domain; [`successor_table`] is the prover's dense side.
//!
//! On the instance index `base_c + j·2^{lg_h} + h`, `Shift = S ⊗ I` is,
//! for each of a class's shifted ranges ([`ClassRegion::shifted`]), one
//! box `(h, j − 1)` over the range's sources and two maps out of it,
//! `source` and `source + 2^{lg_h}`: one [`Accessor::eval_pair`] per
//! range. A class of one padded block contributes nothing. The `j` axis is
//! `lg_t` wide. A fresh-sponge class's pads are included: `Preimages` is
//! defined on every instance of the padded axis ([`super::tables`]).
//!
//! [`ClassRegion::shifted`]: crate::keccak::sponge::ClassRegion::shifted

use morps_core::F128;
#[cfg(any(test, feature = "testing"))]
use morps_core::sym::Arith;
use morps_field::eq_table;

use super::layout::HashLayout;
use super::{Accessor, Field};

/// The successor's source and target accessors, one pair per shifted
/// range of each class ([`ClassRegion::shifted`]). Both index the `ν`-bit
/// instance axis with fields `(h: lg_h, extent hashes, stride 1)` and
/// `(j: lg_t, the range's sources [lo − 1, end − 1), stride 2^{lg_h})`, at
/// offsets `base_c` and `base_c + 2^{lg_h}`.
///
/// [`ClassRegion::shifted`]: crate::keccak::sponge::ClassRegion::shifted
///
/// # Panics
///
/// If a class window does not fit the instance axis.
pub fn successor_pairs(layout: &HashLayout) -> Vec<(Accessor, Accessor)> {
    let nu = layout.lay.nu;
    let mut out = Vec::new();
    // One pair a class and range, every child's copy on the child axis.
    let input = layout.lay.groups.iter().flat_map(|a| a.first..a.first + a.one);
    for (ci, c) in input.map(|ci| (ci, &layout.lay.classes[ci])) {
        let lg_t = c.blocks.next_power_of_two().trailing_zeros() as usize;
        for r in &c.shifted {
            let mut fields = vec![Field::new(c.lg_h, c.hashes, 1), Field::range(lg_t, r.start - 1, r.end - 1, c.hashes)];
            fields.extend(layout.child_instances(ci));
            let src = Accessor::new(nu, c.base, fields.clone()).unwrap_or_else(|e| panic!("shift: class at {}: {e}", c.base));
            let dst = Accessor::new(nu, c.base + c.hashes, fields).unwrap_or_else(|e| panic!("shift: class at {}: {e}", c.base));
            out.push((src, dst));
        }
    }
    out
}

/// `S̃ᵀ(r, r_m)` in closed form, `Σ_h eq(r_m, h) · eq(r, succ(h))`: the
/// extension of [`successor_table`] at `r_m`. `r` is the landed
/// `Preimages` claim's instance point, `r_m` a later sumcheck's landing;
/// both `ν` coordinates, LSB-first.
///
/// # Panics
///
/// If either point is not `ν` coordinates.
#[cfg(any(test, feature = "testing"))]
pub fn successor_eval<V: Arith>(layout: &HashLayout, r: &[V], r_m: &[V]) -> V {
    let nu = layout.lay.nu;
    assert_eq!(r.len(), nu, "successor_eval: one coordinate per instance bit");
    assert_eq!(r_m.len(), nu, "successor_eval: one coordinate per instance bit");
    let mut acc = V::zero();
    for (src, dst) in successor_pairs(layout) {
        acc = acc.add(&src.eval_pair(&dst, r_m, r));
    }
    acc
}

/// The prover's side: `2^ν` entries, `f(h) = eq(r, succ(h))` at an
/// instance whose successor is in a shifted range, zero elsewhere
/// ([`eq_table`] scattered by the successor). Its extension is
/// `successor_eval`.
///
/// # Panics
///
/// If `r` is not `ν` coordinates.
pub fn successor_table(layout: &HashLayout, r: &[F128]) -> Vec<F128> {
    let nu = layout.lay.nu;
    assert_eq!(r.len(), nu, "successor_table: one coordinate per instance bit");
    let eqt = eq_table(r);
    let mut out = vec![F128::ZERO; 1usize << nu];
    for c in &layout.lay.classes {
        for j in c.shifted.iter().flat_map(|r| r.start - 1..r.end - 1) {
            for h in 0..c.hashes {
                let inst = c.instance(j, h);
                out[inst] = eqt[inst + c.hashes];
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keccak::region::fixtures::{duplex_layout, measured_layout};
    use morps_core::mle::eval_mle;
    use morps_core::sym::{Counted, Counting};
    use morps_core::testing::SplitMix;
    use morps_field::ZipEq;

    /// The two layouts every test here runs on.
    fn layouts() -> Vec<HashLayout> {
        vec![duplex_layout(), measured_layout()]
    }

    /// **Test 1.** The closed form is the table's multilinear extension,
    /// at both shapes and at several points.
    #[test]
    fn successor_eval_is_the_tables_mle() {
        for (li, layout) in layouts().into_iter().enumerate() {
            let nu = layout.lay.nu;
            let mut rng = SplitMix(0x5417 ^ li as u64);
            for _ in 0..3 {
                let r = rng.point(nu);
                let r_m = rng.point(nu);
                assert_eq!(successor_eval(&layout, &r, &r_m), eval_mle(&successor_table(&layout, &r), &r_m), "nu = {nu}");
            }
        }
    }

    /// Test 2. The table is nonzero exactly at the instances whose
    /// successor is in a shifted range (every block `j + 1 < t_pad` of a
    /// fresh-sponge class, pads included; a wide call's blocks on the
    /// transcript), and nowhere in the alignment gaps or the tail.
    #[test]
    fn the_table_is_supported_on_instances_with_a_successor() {
        for (li, layout) in layouts().into_iter().enumerate() {
            let nu = layout.lay.nu;
            let mut want = vec![false; 1usize << nu];
            for c in &layout.lay.classes {
                for j in 0..c.blocks.next_power_of_two() {
                    if c.shifted.iter().any(|r| r.contains(&(j + 1))) {
                        for h in 0..c.hashes {
                            want[c.instance(j, h)] = true;
                        }
                    }
                }
            }
            let mut rng = SplitMix(0x5099 ^ li as u64);
            let table = successor_table(&layout, &rng.point(nu));
            let got: Vec<bool> = table.iter().map(|v| *v != F128::ZERO).collect();
            assert_eq!(got, want, "nu = {nu}");
            assert!(want.iter().any(|&b| b), "no class has a shift at all");
            assert!(want.iter().any(|&b| !b), "every instance has a successor");
        }
    }

    /// **Test 3.** The pairs are the layout's windows: a source maps its
    /// box onto the instances with a successor, and the target onto
    /// their successors, one hash axis higher.
    #[test]
    fn the_pairs_are_the_class_windows() {
        for layout in layouts() {
            let shifted: usize = layout.lay.classes.iter().map(|c| c.hashes * c.shifted.iter().map(ExactSizeIterator::len).sum::<usize>()).sum();
            let mut cells = 0usize;
            for (src, dst) in successor_pairs(&layout) {
                assert_eq!(src.bits, layout.lay.nu);
                assert_eq!(src.fields, dst.fields, "a pair shares its fields");
                assert_ne!(src.offset, dst.offset, "a pair differs in its offset");
                let s: Vec<usize> = src.cells().map(|(_, f)| f).collect();
                let d: Vec<usize> = dst.cells().map(|(_, f)| f).collect();
                assert_eq!(s.len(), d.len());
                let hashes = dst.offset - src.offset;
                for (a, b) in s.iter().zip(&d) {
                    assert_eq!(*b, a + hashes, "the target is the successor");
                }
                cells += s.len();
            }
            assert_eq!(cells, shifted, "the pairs cover every shifted instance");
        }
    }

    /// **Test 4.** The successor really is `HashTables`' own shift: the
    /// table this module scatters is the predecessor relation the
    /// witness side built `Preimages` with, read the other way round.
    #[test]
    fn successor_table_is_the_tables_shift() {
        let layout = duplex_layout();
        let nu = layout.lay.nu;
        let mut rng = SplitMix(0x9117);
        let r = rng.point(nu);
        let table = successor_table(&layout, &r);
        let eqt = eq_table(&r);
        // `Preimages_inst` takes `Y_{inst − hashes}` exactly when
        // `inst` is at a shifted block `j` — `HashTables::new`'s loop,
        // written out.
        let mut want = vec![F128::ZERO; 1usize << nu];
        for c in &layout.lay.classes {
            for j in c.shifted.iter().flat_map(Clone::clone) {
                for h in 0..c.hashes {
                    let inst = c.instance(j, h);
                    want[inst - c.hashes] += eqt[inst];
                }
            }
        }
        assert_eq!(table, want);
        // The transcript's shift is its wide calls alone: not every real
        // block past the first, and no pad block.
        let t = &layout.lay.classes[crate::keccak::classes::TRANSCRIPT];
        let shifted: usize = t.shifted.iter().map(ExactSizeIterator::len).sum();
        assert!(0 < shifted && shifted < t.blocks - 1, "the transcript's shift is {:?}", t.shifted);
        assert!(t.shifted.iter().all(|r| r.end <= t.blocks), "a transcript pad block is shifted");
    }

    /// The census: what `successor_eval` costs a verifier at the measured
    /// shape (replayed in the counting ring), and the pair walk's live states
    /// per class. Run with `cargo test -p morps-iop region -- --nocapture`.
    #[test]
    fn successor_multiplication_census() {
        let layout = measured_layout();
        let nu = layout.lay.nu;
        let mut rng = SplitMix(0xCE1155);
        let (r, r_m) = (rng.point(nu), rng.point(nu));
        let cr: Vec<Counted> = r.iter().map(|&x| Counted(x)).collect();
        let cm: Vec<Counted> = r_m.iter().map(|&x| Counted(x)).collect();
        Counting::reset();
        let got = successor_eval(&layout, &cr, &cm);
        let muls = Counting::total();
        assert_eq!(got.0, successor_eval(&layout, &r, &r_m), "the counted run is the real one");

        let pairs = successor_pairs(&layout);
        let states: Vec<usize> = pairs
            .iter()
            .map(|(s, d)| morps_cart::affine::live(&morps_cart::affine::Affine::Pair((**s).clone(), (**d).clone())).expect("inside the walk's bounds"))
            .collect();
        println!(
            "\nsuccessor census, nu = {nu}: {muls} multiplications over {} class pairs, \
             states {states:?}",
            pairs.len()
        );
        for ((s, d), n) in pairs.iter().zip_eq(&states) {
            println!("  class at {:>5}: hashes {:>4}, sources {:>3}..{:<3}, {n} states", s.offset, s.fields[0].extent, d.fields[1].lo, d.fields[1].extent);
        }
        assert!(muls > 0, "the closed form spent no multiplications at all");
    }
}
