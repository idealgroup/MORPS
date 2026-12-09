//! The prover's contraction: `P[inst]`, an in-block state weight applied
//! to every instance's cells, and the landed value a factor and a weight
//! make of it. [`p_table`] and [`contract`] are re-exported by
//! [`super::select`], whose protocol they serve and whose terms
//! (`select::Term`) they contract.
//!
//! [`p_table`] folds a body's groups once each over the whole instance axis,
//! or takes the lane path; `p_table_dense` is the oracle every path is
//! tested against (`docs/sumcheck-kernels.md` §7.3).

use morps_core::F128;
use morps_core::mle::fold_words;
use morps_field::{ZipEq, eq_table};

use super::layout::Side;
use super::select::StateTerm;
use super::tables::HashTables;
use crate::keccak::Lane;
use crate::keccak::layout::{BLOCK_CELLS, LIVE_CELLS, STATE_VARS};
use morps_cart::affine::Field;

// --------------------------------------------- the prover's contraction

/// The contraction the prover spends its time in — per term of the batch,
/// the in-block weight applied to every instance's cells:
///
/// ```text
/// P[inst] = Σ_b scale_b · Σ_{l ∈ [lo_b, extent_b)} eq(ρ_b, l) · T(inst, offset_b + l)
/// ```
///
/// over a term's body (one entry per region piece, or the whole landed
/// weight for a [`Carried`](super::select::Carried) claim), `T` the
/// `side`'s bit table. Public for the bench's phase profile.
///
/// A body of many groups — a [`Carried`](super::select::Carried) claim's
/// landed weight, one group an entry — is contracted at once on the
/// **lane** path (`p_table_lanes`): its dense weight over the block
/// ([`super::select::terms_table`]) as byte tables, read instance by
/// instance off the side's lanes. Otherwise the body is walked in groups
/// (`groups_of`), each on one of two paths with one answer:
///
/// * the **kernel** path, when every entry of the group is a single
///   stride-1 field and the instance axis fills whole words (`ν ≥ 6`):
///   [`morps_core::mle::fold_words`] over the side's cell-major bits, once
///   per group (`add_group_folded`);
/// * the **dense** path otherwise, a per-cell scan per instance, all such
///   groups in one pass.
pub fn p_table(tables: &HashTables, side: Side, body: &[StateTerm]) -> Vec<F128> {
    let nu = tables.layout.lay.nu;
    let groups = groups_of(body);
    if groups.len() >= LANE_PATH_GROUPS {
        return p_table_lanes(tables, side, &super::select::terms_table(body));
    }
    let mut out = vec![F128::ZERO; 1usize << nu];
    // Whatever the grouping leaves unfoldable goes down the dense path
    // **together**, as one pass over the instances.
    let mut dense: Vec<StateTerm> = Vec::new();
    for g in groups {
        if nu >= 6 && entry_foldable(&body[g[0]]) {
            add_group_folded(tables, side, body, &g, &mut out);
        } else {
            dense.extend(g.iter().map(|&i| body[i].clone()));
        }
    }
    if !dense.is_empty() {
        for (o, v) in out.iter_mut().zip_eq(p_table_dense(tables, side, &dense)) {
            *o += v;
        }
    }
    out
}

/// The group count from which [`p_table`] takes the lane path: one lane
/// contraction costs about what a few groups' folds do (`fold_words` over
/// a window of the block's cells each), whatever the body's length. At
/// the deployed proof's shape thresholds 2, 3 and 4 measure alike; one
/// group (every term) is slower than the folds.
const LANE_PATH_GROUPS: usize = 4;

/// [`p_table`] from a dense weight `w` over the block's 4,096 cells
/// (ghosts read as zero): `P[inst] = Σ_cell w(cell)·T(inst, cell)`, each
/// instance's 25 lanes reduced through byte tables of `w`
/// ([`morps_core::bytetab::contract_lanes`]), the witness layer's `S(h)`. An
/// instance equal to the pads' image ([`HashTables::at_image`]) takes the
/// image's reduction, computed once; a zero one is zero.
fn p_table_lanes(tables: &HashTables, side: Side, w: &[F128]) -> Vec<F128> {
    use morps_core::bytetab::{ByteTables, contract_lanes};
    debug_assert_eq!(w.len(), BLOCK_CELLS);
    // The image's lanes, read off their grid words.
    let block = tables.at_image(side).block.words();
    let image = Lane::ALL.map(|l| block[l.word()]);
    let out = contract_lanes(&ByteTables::new(w, Lane::ALL.map(Lane::word).into_iter()), tables.side(side), &image);
    assert_eq!(out.len(), 1usize << tables.layout.lay.nu, "a block of lanes an instance");
    out
}

/// The body's foldable `(rho_low, scale)` groups, as index lists in first
/// appearance order. A group is one cut map over a single local axis,
/// folded once over the union of its ranges ([`add_group_folded`]).
///
/// Disjointness is part of the key: a cut map holds one cell per local
/// index, and collapsing two overlapping entries would, in characteristic
/// 2, drop a contribution. An entry the kernel cannot take is a group of
/// its own. Quadratic in the body's length.
fn groups_of(body: &[StateTerm]) -> Vec<Vec<usize>> {
    /// Two foldable entries whose cell ranges share no local index.
    fn disjoint(a: &StateTerm, b: &StateTerm) -> bool {
        let (x, y) = (&a.low.fields[0], &b.low.fields[0]);
        x.extent <= y.lo || y.extent <= x.lo
    }
    let mut out: Vec<Vec<usize>> = Vec::new();
    'entry: for (i, b) in body.iter().enumerate() {
        if entry_foldable(b) {
            for g in out.iter_mut() {
                let head = &body[g[0]];
                if entry_foldable(head) && head.scale == b.scale && head.rho_low == b.rho_low && g.iter().all(|&j| disjoint(&body[j], b)) {
                    g.push(i);
                    continue 'entry;
                }
            }
        }
        out.push(vec![i]);
    }
    out
}

/// Whether one body entry has the shape the kernel folds: an in-block
/// accessor of one stride-1 field (so the local index is the whole of
/// `rho_low` and the cells are the contiguous `offset + [lo, extent)`),
/// with a point width the fold can split and an index width whose cells
/// fit `add_group_folded`'s `u16` cut map beside the sentinel.
fn entry_foldable(b: &StateTerm) -> bool {
    b.low.bits <= STATE_VARS
        && b.low.fields.len() == 1
        && b.low.fields[0].stride == 1
        && b.low.fields[0].lg <= STATE_VARS
        && b.rho_low.len() == b.low.fields[0].lg
}

/// The local index a window slot reads no cell at: the sentinel of
/// [`add_group_folded`]'s cut map (a block's [`BLOCK_CELLS`] cells fit a
/// `u16` well below it).
const OUTSIDE: u16 = u16::MAX;

/// [`p_table`] through [`morps_core::mle::fold_words`], one group at a
/// time, the group's contribution added into `out`.
///
/// A group is `fold_words(lg' + ν, ρ_low reversed, scale, word)` over the
/// cell-major bit table `B[(u << ν) | inst] = T(inst, cell_of[u])`, zero
/// where `cell_of` is [`OUTSIDE`]: the fold binds the top `lg'` variables
/// (the local cell) with `eq(ρ_low, ·)` and leaves the `2^ν` instance
/// entries, which is `P`, scaled. `rs` is the kernel's binding order
/// (`rs[0]` binds the top variable), so it is the folded half of `ρ_low`
/// reversed. `word(wi)` is the 64 instance bits at `64·(wi mod 2^{ν−6})`
/// of local slot `wi >> (ν−6)`: one word of
/// [`HashTables::cell_major`]'s row `cell_of[u]`.
///
/// The group's entries are disjoint, so
///
/// ```text
/// Σ_entries scale · Σ_{l ∈ [lo_e, extent_e)} eq(ρ_low, l) · T(inst, offset_e + l)
///   = scale · Σ_{l ∈ union} eq(ρ_low, l) · T(inst, cell_of[l])
/// ```
///
/// and the fold runs over the smallest aligned window of the union,
/// `lg' = `[`window`]. Every cell of it shares the top `lg − lg'` bits `h`
/// of its local index, so
///
/// ```text
/// Σ_{l ∈ union} eq(ρ_low, l) · T(inst, cell_of[l])
///   = [Π_{j ≥ lg'} eq(ρ_j, h_{j−lg'})]
///     · Σ_u eq(ρ_low[..lg'], u) · T(inst, cell_of[(h << lg') + u])
/// ```
///
/// and the scale absorbs the fixed bits' factors (`lg − lg'`
/// multiplications). The window may have holes, hence the sentinel. The
/// result equals the full-width per-entry fold.
///
/// # Panics
///
/// If any entry of the group fails [`entry_foldable`], or `ν < 6`.
fn add_group_folded(tables: &HashTables, side: Side, body: &[StateTerm], group: &[usize], out: &mut [F128]) {
    let nu = tables.layout.lay.nu;
    assert!(nu >= 6, "add_group_folded: an instance axis narrower than a word");
    let head = &body[group[0]];
    assert!(entry_foldable(head), "add_group_folded: this body is not the kernel's shape");
    let lg = head.low.fields[0].lg;

    // The union of the group's ranges, and the aligned window holding it.
    let (mut ulo, mut ulast) = (usize::MAX, 0usize);
    for &i in group {
        let f = &body[i].low.fields[0];
        ulo = ulo.min(f.lo);
        ulast = ulast.max(f.extent - 1);
    }
    let lgw = window(&Field::range(lg, ulo, ulast + 1, 1));
    let base = (ulo >> lgw) << lgw;

    // The cut map over the window: which flat cell each local slot reads,
    // or nothing. The ranges are disjoint, so no slot is written twice.
    let mut cell_of = vec![OUTSIDE; 1usize << lgw];
    for &i in group {
        let b = &body[i];
        assert!(entry_foldable(b), "add_group_folded: this body is not the kernel's shape");
        let f = &b.low.fields[0];
        for l in f.lo..f.extent {
            let slot = &mut cell_of[l - base];
            debug_assert_eq!(*slot, OUTSIDE, "add_group_folded: the ranges overlap at {l}");
            *slot = u16::try_from(b.low.offset + l).expect("an in-block cell fits a u16");
        }
    }

    // The bits the window fixes leave the fold, on the scale.
    let mut scale = head.scale;
    for (j, &rho) in head.rho_low.iter().enumerate().skip(lgw) {
        let one = (base >> j) & 1 == 1;
        scale *= if one { rho } else { F128::ONE + rho };
    }
    // A point is LSB-first; the kernel wants binding order.
    let rs: Vec<F128> = head.rho_low[..lgw].iter().rev().copied().collect();

    // The pads' image as an offset: at the instances the side marks
    // ([`HashTables::at_image`]) the fold reads `T ⊕ K` — zero for a
    // pad — and the image's own contraction, one constant `κ`, goes back
    // on at them after. In characteristic 2 that is exact:
    // `P = P(T ⊕ Z·K) + Z·κ`, `κ = scale·Σ_u eq(ρ_low, u)·K(cell_of[u])`,
    // whatever the marked set `Z`. A word every slab of which is a pad's
    // is then zero, and `fold_words` skips it.
    let at = tables.at_image(side);
    let image: Vec<u64> = cell_of.iter().map(|&c| if c != OUTSIDE && at.block.get(usize::from(c)) { !0 } else { 0 }).collect();
    let kappa = eq_table(&head.rho_low[..lgw]).iter().zip_eq(&image).fold(F128::ZERO, |a, (&e, &k)| if k != 0 { a + e } else { a });
    let kappa = scale * kappa;

    let row = 1usize << (nu - 6);
    let cells = tables.cell_major(side);
    // The marked instances' words, read by the fold a word at a time.
    let marked = at.instances.words();
    // Each local slot's first word in the cell-major table: its cell's
    // row, or the zero row past the live ones ([`LIVE_CELLS`]) for a slot
    // outside every range, whose image word is zero too — so the fold's
    // word is one load and an XOR, with no branch and no lane lookup.
    let starts: Vec<usize> = cell_of
        .iter()
        .map(|&c| {
            let live = if c == OUTSIDE { None } else { Lane::of_cell(usize::from(c)) };
            row * live.map_or(LIVE_CELLS, |(l, z)| l.packed_cell(z))
        })
        .collect();
    let part = fold_words(lgw + nu, &rs, scale, |wi| {
        let (u, g) = (wi >> (nu - 6), wi & (row - 1));
        cells[starts[u] + g] ^ (image[u] & marked[g])
    });
    for (g, (o, v)) in out.chunks_mut(64).zip_eq(part.chunks(64)).enumerate() {
        let z = marked[g];
        for (t, (o, &v)) in o.iter_mut().zip_eq(v).enumerate() {
            *o += if (z >> t) & 1 == 1 { v + kappa } else { v };
        }
    }
}

/// The smallest aligned power-of-two window of the local cell axis that
/// contains a range: the least `lg'` with `lo >> lg' == (extent − 1) >> lg'`.
/// `lg` always qualifies, so the search terminates; a one-cell range
/// returns `0`. Applied to a group's union range ([`add_group_folded`]).
fn window(f: &Field) -> usize {
    let last = f.extent - 1;
    (0..=f.lg).find(|&j| (f.lo >> j) == (last >> j)).expect("the padded width always contains the range")
}

/// [`p_table`] cell by cell: the entries' `(flat cell, weight)` pairs once
/// ([`Accessor::rows`] where the entry has one, [`Accessor::cells`]
/// otherwise), then one pass over them per instance. Any accessor, any
/// `ν`: the fallback and the kernel path's oracle.
fn p_table_dense(tables: &HashTables, side: Side, body: &[StateTerm]) -> Vec<F128> {
    let instances = 1usize << tables.layout.lay.nu;
    let mut cells: Vec<(usize, F128)> = Vec::new();
    for b in body {
        let eqt = eq_table(&b.rho_low);
        match b.low.rows() {
            Some((run, tuples)) => {
                for (base_local, base_flat) in tuples {
                    for l in run.clone() {
                        cells.push((base_flat + l, b.scale * eqt[base_local | l]));
                    }
                }
            }
            None => {
                for (local, flat) in b.low.cells() {
                    cells.push((flat, b.scale * eqt[local]));
                }
            }
        }
    }
    (0..instances)
        .map(|inst| {
            let base = inst * BLOCK_CELLS;
            cells.iter().fold(F128::ZERO, |a, &(c, w)| if tables.bit(side, base + c) { a + w } else { a })
        })
        .collect()
}

/// A landed claim's value from the tables: the instance table dotted with
/// the per-instance in-block contraction,
///
/// ```text
/// Σ_inst factor[inst] · P[inst],   P = p_table(tables, side, terms)
/// ```
///
/// — the oracle for a claim whose instance factor is not an `eq` at a
/// point (every [`Carried`](super::select::Carried) claim). `factor` is
/// that factor's dense `2^ν` table ([`Accessor::table`](super::Accessor::table)
/// for a box, [`super::shift::successor_table`] for a shift). Public as
/// the pipeline test's oracle.
///
/// It shares `p_table` with the prover, so it checks the factor and the
/// terms against the tables, not `p_table` against itself; the independent
/// route is `TableClaim::check`'s
/// (`fold_bits` against the dense
/// [`TableClaim::weight_table`](super::select::TableClaim::weight_table)).
pub fn contract(tables: &HashTables, side: Side, factor: &[F128], terms: &[StateTerm]) -> F128 {
    let p = p_table(tables, side, terms);
    debug_assert_eq!(factor.len(), p.len(), "contract: the factor is not the instance axis");
    factor.iter().zip_eq(&p).fold(F128::ZERO, |a, (&f, &pi)| a + f * pi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keccak::region::Accessor;
    use crate::keccak::region::fixtures::{honest_set, measured, small};
    use crate::keccak::region::layout::HashLayout;
    use crate::keccak::region::select::{InstanceFactor, pieces, terms_of};
    use morps_core::testing::SplitMix;

    /// Whether `p_table` takes the kernel path over the whole of this body: an
    /// instance axis of whole words and every entry `entry_foldable`.
    fn foldable(nu: usize, body: &[StateTerm]) -> bool {
        nu >= 6 && body.iter().all(entry_foldable)
    }

    /// Test 9. The kernel contraction is the dense one, term for term, for
    /// every expressible region of both sides at both fixtures' shapes, and
    /// every term takes the kernel path. The small fixture is `ν = 6`, the
    /// kernel's floor of one instance word.
    #[test]
    fn the_kernel_contraction_is_the_dense_one() {
        let s = small();
        for (fixture, t) in [("small", &s.tables), ("measured", &measured())] {
            let nu = t.layout.lay.nu;
            assert!(nu >= 6, "{fixture}: nu = {nu} is below the kernel's floor");
            for (i, side) in [Side::Hashes, Side::Preimages].into_iter().enumerate() {
                let set = honest_set(t, side, 0xF01D ^ (i as u64));
                let terms = terms_of(&t.layout, &set, &[]).unwrap();
                assert!(!terms.is_empty(), "{fixture} {side:?}: no terms");
                for (ti, term) in terms.iter().enumerate() {
                    assert!(foldable(nu, &pieces(&term.body)), "{fixture} {side:?} term {ti}: not the kernel's shape");
                    assert_eq!(p_table(t, side, &pieces(&term.body)), p_table_dense(t, side, &pieces(&term.body)), "{fixture} {side:?} term {ti}");
                }

                // A **carried** claim's body is many entries at many
                // scales, which a region piece's never is: the same two
                // paths over every term's body at once.
                let mut rng = SplitMix(0xCA881E ^ (i as u64));
                let body: Vec<StateTerm> = terms.iter().flat_map(|term| pieces(&term.body)).map(|b| StateTerm { scale: rng.f128(), ..b }).collect();
                assert_eq!(p_table(t, side, &body), p_table_dense(t, side, &body), "{fixture} {side:?}: a whole landed weight as one body");
            }
        }
    }

    /// The lane path is the dense contraction on every term's body and on
    /// the whole landed weight as one body, both sides, both fixtures.
    #[test]
    fn the_lane_contraction_is_the_dense_one() {
        use crate::keccak::region::select::terms_table;
        let s = small();
        for (fixture, t) in [("small", &s.tables), ("measured", &measured())] {
            for (i, side) in [Side::Hashes, Side::Preimages].into_iter().enumerate() {
                let set = honest_set(t, side, 0x1A4E ^ (i as u64));
                let terms = terms_of(&t.layout, &set, &[]).unwrap();
                let mut rng = SplitMix(0x1A4E5 ^ (i as u64));
                let whole: Vec<StateTerm> = terms.iter().flat_map(|term| pieces(&term.body)).map(|b| StateTerm { scale: rng.f128(), ..b }).collect();
                assert!(groups_of(&whole).len() >= LANE_PATH_GROUPS, "{fixture} {side:?}: the whole weight takes the lane path");
                let bodies: Vec<Vec<StateTerm>> = terms.iter().map(|term| pieces(&term.body)).chain([whole.clone()]).collect();
                for (ti, body) in bodies.iter().map(|b| &b[..]).enumerate() {
                    assert_eq!(p_table_lanes(t, side, &terms_table(body)), p_table_dense(t, side, body), "{fixture} {side:?} body {ti}");
                }
            }
        }
    }

    /// The pads' image as an offset is exact for any marked set
    /// ([`HashTables::at_image`]): the kernel contraction against the dense
    /// one on both sides at both fixtures, with the tables' own marks, none,
    /// every instance, and every other word.
    #[test]
    fn the_image_offset_is_exact_for_any_marked_set() {
        let s = small();
        for (fixture, t) in [("small", &s.tables), ("measured", &measured())] {
            for (i, side) in [Side::Hashes, Side::Preimages].into_iter().enumerate() {
                let at = t.at_image(side);
                let image = at.block.words().to_vec();
                let dense = t.side_dense(side);
                let mut whole = 0;
                for (g, &w) in at.instances.words().iter().enumerate() {
                    whole += usize::from(w == !0);
                    for b in (0..64).filter(|b| (w >> b) & 1 == 1) {
                        let inst = 64 * g + b;
                        let block = &dense[inst * BLOCK_CELLS / 64..(inst + 1) * BLOCK_CELLS / 64];
                        assert_eq!(block, &image[..], "{fixture} {side:?}: instance {inst} is marked and not the image");
                    }
                }
                // On `Preimages` only a fresh-sponge pad block past a pad
                // block holds the image, and the measured shape's leaves fill
                // their blocks; "every instance" below marks whole words.
                if fixture == "measured" && side == Side::Hashes {
                    assert!(whole > 0, "{fixture} {side:?}: no whole word of the image");
                }
                let set = honest_set(t, side, 0x1A6E ^ (i as u64));
                let terms = terms_of(&t.layout, &set, &[]).unwrap();
                let body: Vec<StateTerm> = terms.iter().flat_map(|term| pieces(&term.body)).collect();
                let want = p_table_dense(t, side, &body);
                assert_eq!(p_table(t, side, &body), want, "{fixture} {side:?}: as marked");
                let is_marked = |inst: usize| at.instances.get(inst);
                for (what, m) in [
                    ("none", t.marked(side, |_| false)),
                    ("every instance", t.marked(side, |_| true)),
                    ("every other word", t.marked(side, |inst| (inst >> 6) % 2 == 0 && is_marked(inst))),
                ] {
                    assert_eq!(p_table(&m, side, &body), want, "{fixture} {side:?}: {what}");
                }
            }
        }
    }

    /// A body's `(rho_low, scale)` groups as `(lg, union lo, union
    /// extent, window)` — what [`add_group_folded`] actually folds, read
    /// off the same [`groups_of`] the prover uses.
    fn group_windows(body: &[StateTerm]) -> Vec<(usize, usize, usize, usize)> {
        groups_of(body)
            .iter()
            .map(|g| {
                let lg = body[g[0]].low.fields[0].lg;
                let lo = g.iter().map(|&i| body[i].low.fields[0].lo).min().unwrap();
                let ex = g.iter().map(|&i| body[i].low.fields[0].extent).max().unwrap();
                (lg, lo, ex, window(&Field::range(lg, lo, ex, 1)))
            })
            .collect()
    }

    /// Test 10. [`window`] is the minimal aligned window of a group's union,
    /// and the one every real group gets: containment (the union fits the
    /// `2^lg'`-aligned block at `lo`), minimality (checked against `lg' − 1`
    /// directly), and the measured shape's numbers spelled out, so a change in
    /// the layout's cuts shows here as a diff. The `Preimages` rollup is 4,096
    /// rows folded for 4,096 cells read.
    #[test]
    fn the_folded_window_is_the_minimal_aligned_one() {
        let s = small();
        for (fixture, t) in [("small", &s.tables), ("measured", &measured())] {
            for (i, side) in [Side::Hashes, Side::Preimages].into_iter().enumerate() {
                let set = honest_set(t, side, 0xF01D ^ (i as u64));
                for (ti, term) in terms_of(&t.layout, &set, &[]).unwrap().iter().enumerate() {
                    for (gi, &(lg, lo, extent, w)) in group_windows(&pieces(&term.body)).iter().enumerate() {
                        let where_ = format!("{fixture} {side:?} term {ti} group {gi} ({lg},{lo},{extent})");
                        assert!(w <= lg, "{where_}: a window wider than the axis");
                        let base = (lo >> w) << w;
                        assert!(lo >= base && extent <= base + (1 << w), "{where_}: [{lo}, {extent}) is not inside the window at {base}");
                        assert!(w == 0 || (lo >> (w - 1)) != ((extent - 1) >> (w - 1)), "{where_}: 2^{} would have held it too", w - 1);
                    }
                }
            }
        }

        // The measured shape's groups, and the windows they get.
        let t = measured();
        for (side, want, want_rows) in [
            // Path.Hashes, Path.Children, SC.Challenges, Leaf.Hashes: a
            // digest each.
            (Side::Hashes, vec![(8, 0, 256, 8), (8, 0, 256, 8), (8, 0, 256, 8), (8, 0, 256, 8)], 1024),
            (Side::Preimages, vec![(8, 0, 256, 8), (8, 0, 256, 8), (10, 0, 1024, 10), (10, 0, 1024, 10), (10, 0, 1024, 10)], 3584),
        ] {
            let set = honest_set(&t, side, 0xB0B ^ (side as u64));
            let terms = terms_of(&t.layout, &set, &[]).unwrap();
            let got: Vec<(usize, usize, usize, usize)> = terms.iter().flat_map(|term| group_windows(&pieces(&term.body))).collect();
            assert_eq!(got, want, "{side:?}: the measured shape's windows");
            let (padded, folded): (usize, usize) = got.iter().fold((0, 0), |(p, w), &(lg, _, _, lgw)| (p + (1 << lg), w + (1 << lgw)));
            // The cells the body really reads — the union is contiguous
            // at this shape, so the ranges tile it and the fold's floor
            // is reached exactly.
            let read: usize = terms.iter().flat_map(|term| pieces(&term.body)).map(|b| b.low.fields[0].count()).sum();
            assert_eq!((folded, read), (want_rows, want_rows), "{side:?}: every cell folded exactly once");
            println!(
                "select window, {side:?}: {folded} rows folded, {padded} on the padded \
                 axes, {read} cells read"
            );
        }
    }

    /// Test 11. An in-block accessor of two fields is not a single stride-1
    /// run, so [`p_table`] routes it to [`p_table_dense`], with the same answer.
    #[test]
    fn an_unfoldable_body_takes_the_dense_path() {
        let t = small().tables;
        let nu = t.layout.lay.nu;
        let mut rng = SplitMix(0xFA11BAC);
        let low = Accessor::new(STATE_VARS, 64, vec![Field::new(3, 8, 1), Field::new(2, 3, 64)]).unwrap();
        let body = vec![StateTerm { scale: rng.f128(), rho_low: rng.point(low.local_bits()), low }];
        assert!(!foldable(nu, &body), "two fields is not the kernel's shape");
        assert_eq!(p_table(&t, Side::Hashes, &body), p_table_dense(&t, Side::Hashes, &body));
        // And `ν` alone can disqualify a body the shape allows.
        let ok = terms_of(&t.layout, &honest_set(&t, Side::Hashes, 0x5A1), &[]).unwrap();
        assert!(foldable(6, &pieces(&ok[0].body)) && !foldable(5, &pieces(&ok[0].body)));
    }

    /// Test 14. Overlapping entries are not collapsed into one cut map: two
    /// identical entries cancel in characteristic 2, so the answer is zero.
    #[test]
    fn overlapping_entries_are_not_one_cut_map() {
        let t = small().tables;
        let ok = terms_of(&t.layout, &honest_set(&t, Side::Hashes, 0x0FA9), &[]).unwrap();
        let e = pieces(&ok[0].body)[0].clone();
        let body = vec![e.clone(), e];
        assert_eq!(groups_of(&body).len(), 2, "an overlap is not one group");
        let got = p_table(&t, Side::Hashes, &body);
        assert_eq!(got, p_table_dense(&t, Side::Hashes, &body));
        assert!(got.iter().all(|&v| v == F128::ZERO), "two identical entries cancel");
    }

    /// The instances a factor can be nonzero at: the hull of the
    /// accessor's own flat indices, or of [`successor_pairs`]' source
    /// cells.
    fn instance_hull(layout: &HashLayout, factor: &InstanceFactor) -> (usize, usize) {
        match factor {
            InstanceFactor::Accessor { high, .. } | InstanceFactor::Lifted { high, .. } => (
                high.offset + high.fields.iter().map(|f| f.stride * f.lo).sum::<usize>(),
                high.offset + high.fields.iter().map(|f| f.stride * (f.extent - 1)).sum::<usize>(),
            ),
            InstanceFactor::Successor { .. } => {
                let (mut lo, mut hi) = (usize::MAX, 0usize);
                for (src, _) in crate::keccak::region::shift::successor_pairs(layout) {
                    for (_, flat) in src.cells() {
                        lo = lo.min(flat);
                        hi = hi.max(flat);
                    }
                }
                (lo, hi)
            }
        }
    }

    /// Test 13. Each region's instance factor is supported on an aligned
    /// window of the instance axis (pinned here), and [`p_table`] must still
    /// fold the whole axis: a round's `c₂ = Σ_j (f₀+f₁)(p₀+p₁)` reads `P`
    /// outside the window where `f₁ = 0 ≠ f₀`, and a window-restricted `P`
    /// lands on `P̃_w(r) ≠ P̃_t(r)`, which [`TableClaim::check`] refutes while
    /// the prover's own terminal identity still holds.
    #[test]
    fn an_instance_window_is_real_but_does_not_bound_the_fold() {
        let t = measured();
        let nu = t.layout.lay.nu;
        for (i, side) in [Side::Hashes, Side::Preimages].into_iter().enumerate() {
            let set = honest_set(&t, side, 0x1157 ^ (i as u64));
            let terms = terms_of(&t.layout, &set, &[]).unwrap();
            let got: Vec<(String, usize)> = terms
                .iter()
                .zip(&set.claims)
                .map(|(term, c)| {
                    let (lo, hi) = instance_hull(&t.layout, &term.factor);
                    // The minimal aligned window holding the hull, at
                    // least 64 wide (`fold_words` wants `n − k ≥ 6`).
                    let w = (0..=nu).find(|&j| (lo >> j) == (hi >> j)).unwrap().max(6);
                    (t.layout.spec(c.region).name.to_string(), 1usize << w)
                })
                .collect();
            println!("select instance windows, {side:?}: {got:?} of {} instances", 1usize << nu);
            for (name, w) in &got {
                let want = match name.as_str() {
                    "SC.Messages" | "SC.Challenges" => 1024,
                    // The cap is 64 transcript blocks from block 1, the
                    // one after the opening's, so the aligned window that
                    // holds blocks [1, 65) is 128 wide. (It was 64 when
                    // the cap was its own one-hash class.)
                    "PCS.Caps" => 128,
                    // One block of the leaf class — its last — and the
                    // class is 64 hashes wide.
                    "Leaf.Hashes" => 64,
                    _ => 512,
                };
                assert_eq!(*w, want, "{name}: the instance window");
            }

            // And `P` is emphatically not zero outside the window, which
            // is the whole of why the fold cannot be restricted to it.
            let (term, _) = terms.iter().zip(&set.claims).next().unwrap();
            let (lo, hi) = instance_hull(&t.layout, &term.factor);
            let p = p_table(&t, side, &pieces(&term.body));
            if hi - lo + 1 < (1usize << nu) {
                assert!((0..1usize << nu).any(|inst| (inst < lo || inst > hi) && p[inst] != F128::ZERO), "{side:?}: P vanishes outside the factor's hull");
            }
        }
    }
}
