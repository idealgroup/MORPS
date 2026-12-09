//! **The trivial PCS** (`docs/pcs-interface.md` §1.2): a test-only
//! [`Pcs`] whose commitment is the cells themselves, two to a digest, and
//! whose opening sends nothing; its verifier evaluates the batch on the
//! cells ([`crate::cs::evaluate`]'s species) and states each constraint's
//! difference as a relation. It binds and hides nothing beyond the stream it
//! is read from, makes no admitted artifact, and refuses a commitment it
//! cannot read in the clear (a recording domain's).

use std::marker::PhantomData;

use crate::channel::{Prover, Shape, Verifier};
use crate::cs::{Constraint, Folded, Grid, Pcs, Sample};
use crate::sym::{Arith, Domain, Sinks, Source};
use crate::{F128, VerifyError};
use morps_hash::Digest;
use morps_hash::prg::ProverSeed;

/// The opening's one phase: no message, the batch's relations.
const OPENING: Shape = Shape::new(&[]);

/// The trivial PCS over `grid`, its hiding marker `M` the plain one a pad
/// mode names (`morps_artifact::mode::Plain`): it hides nothing, so a
/// hiding marker would be a lie the types cannot refuse here.
#[derive(Clone, Debug)]
pub struct TrivialPcs<M> {
    grid: Grid,
    _mode: PhantomData<M>,
}

impl<M> TrivialPcs<M> {
    /// The trivial PCS over `grid`.
    pub fn new(grid: Grid) -> Self {
        Self { grid, _mode: PhantomData }
    }
}

/// Two cells as one digest: each its sixteen little-endian bytes, as
/// [`crate::channel::bytes_as_elements`] reads them back.
fn digest(pair: &[F128]) -> Digest {
    let mut d = [0u8; 32];
    for (k, c) in pair.iter().enumerate() {
        d[16 * k..16 * (k + 1)].copy_from_slice(&c.to_le_bytes());
    }
    d
}

impl<M: Copy + 'static> Pcs for TrivialPcs<M> {
    type Mode = M;
    type ProverData = ();
    type Sampled = ();
    type Opened = ();

    fn grid(&self) -> Grid {
        self.grid
    }

    /// `⌈packed_len / 2⌉` digests: the cells, two to a digest.
    fn commitment_len(&self) -> usize {
        self.grid.packed_len().div_ceil(2)
    }

    /// The cells as digests; nothing is drawn.
    fn commit(&self, cells: &[F128], _: ProverSeed) -> (Vec<Digest>, ()) {
        assert_eq!(cells.len(), self.grid.packed_len(), "the box's cells");
        (cells.chunks(2).map(digest).collect(), ())
    }

    /// No sample: nothing squeezed or sent.
    fn sample<S: Sinks>(&self, _: &(), _: &mut Prover<S>) {}

    /// Sends nothing.
    fn open<S: Sinks>(&self, _: &(), _: &(), _: &[Constraint], _: &[Folded<'_>], _: &mut Prover<S>) {}

    fn advice<'a>(&self, _: &'a ()) -> crate::query::Advice<'a> {
        crate::query::Advice::none()
    }

    /// Each constraint's left-hand side on the commitment's cells, minus its
    /// value, stated as a relation in one empty phase.
    ///
    /// # Errors
    ///
    /// A commitment of another length or with a hidden element, a batch that
    /// does not fit the box, a relation that fails where the domain decides.
    fn verify<D: Domain>(&self, commitment: &[D::Val], _: &Sample<D::Val>, batch: &[Constraint<D::Val>], v: &mut Verifier<D>) -> Result<(), VerifyError> {
        if commitment.len() != 2 * self.commitment_len() {
            return Err(VerifyError::Setup(format!("a commitment of {} elements, this PCS commits {}", commitment.len(), 2 * self.commitment_len())));
        }
        let cells: Vec<F128> = commitment[..self.grid.packed_len()]
            .iter()
            .map(|x| x.public().ok_or_else(|| VerifyError::Setup("the trivial PCS reads its commitment in the clear".into())))
            .collect::<Result<_, _>>()?;
        for c in batch {
            c.fits(&self.grid)?;
        }
        let k = v.constants();
        let grid = self.grid;
        // `Σ_{u: bit_u(cell)} w_u`: a cell's bits against a slot vector.
        let bits_at =
            |idx: usize, w: &[D::Val]| w.iter().enumerate().filter(|&(u, _)| grid.packed_bit(&cells, idx, u)).fold(D::Val::zero(), |a, (_, wu)| a.add(wu));
        let lhs: Vec<D::Val> = batch
            .iter()
            .map(|c| {
                let mut got = D::Val::zero();
                if let Some(r1) = &c.rank1 {
                    let (cols, rows) = r1.point.split_at(grid.log_wit_cols);
                    let (rows, cols) = (crate::mle::eq_table_in(rows), crate::mle::eq_table_in(cols));
                    for (x, ex) in rows.iter().take(grid.p_rows).enumerate() {
                        let row =
                            cols.iter().enumerate().fold(D::Val::zero(), |a, (col, ec)| a.add(&ec.mul(&bits_at((x << grid.log_wit_cols) + col, &r1.weights))));
                        got = got.add(&ex.mul(&row));
                    }
                }
                for (idx, shape, g) in &c.cells {
                    got = got.add(&if shape.is_field() {
                        g.mul(&k.constant(cells[*idx]))
                    } else {
                        let w: Vec<D::Val> = shape.weights(F128::ONE).into_iter().map(|x| k.constant(x)).collect();
                        g.mul(&bits_at(*idx, &w))
                    });
                }
                for t in &c.tensors {
                    let e = crate::mle::eq_table_in(&t.point);
                    let block = e.iter().enumerate().fold(D::Val::zero(), |a, (j, ej)| a.add(&ej.mul(&k.constant(cells[t.first + j]))));
                    got = got.add(&t.coeff.mul(&block));
                }
                got.add(&c.value)
            })
            .collect();
        v.run_phase(OPENING, 0, |src| {
            for r in lhs {
                src.emit(r);
            }
            Ok(())
        })
        .map_err(crate::error::at("the trivial opening"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cs::{CellShape, LinearClaim, lift_batch};
    use crate::sym::{Native, Plain};
    use crate::testing::SplitMix;
    use crate::wire::ProofReader;
    use morps_field::ZipEq;

    /// The trivial PCS at `Native`: an honest batch (a rank-1 claim with a
    /// field cell beside it, an `Explicit` cell, a field tensor) verifies,
    /// and a wrong value or a moved cell is refused.
    #[test]
    fn the_trivial_pcs_verifies_what_the_cells_satisfy() {
        let mut r = SplitMix(0x7121);
        let grid = Grid::split(3, 1, 2);
        let pcs = TrivialPcs::<()>::new(grid);
        let cells: Vec<F128> = (0..grid.packed_len()).map(|_| r.f128()).collect();
        let point: Vec<F128> = (0..grid.log_wit_cols + grid.log_row_cube()).map(|_| r.f128()).collect();
        let weights: Vec<F128> = (0..128).map(|_| r.f128()).collect();
        let mut lin = Constraint::linear(&LinearClaim { point, weights, value: F128::ZERO }, &grid).unwrap();
        lin.cells.push((13, CellShape::Field, r.f128()));
        let explicit = Constraint {
            rank1: None,
            cells: vec![(5, CellShape::Explicit((0..128).map(|_| r.f128()).collect()), r.f128())],
            value: F128::ZERO,
            tensors: Vec::new(),
        };
        let tensor = Constraint {
            rank1: None,
            cells: Vec::new(),
            value: F128::ZERO,
            tensors: vec![crate::cs::FieldTensor { first: 12, point: vec![r.f128(), r.f128()], coeff: r.f128() }],
        };
        let mut batch = vec![lin, explicit, tensor];
        let values = crate::cs::evaluate(&grid, &cells, &batch).unwrap();
        for (c, v) in batch.iter_mut().zip_eq(values) {
            c.value = v;
        }
        // `cut` elements dropped off the commitment's end.
        let run = |cells: &[F128], batch: &[Constraint], cut: usize| -> Result<(), VerifyError> {
            let (digests, pd) = pcs.commit(cells, ProverSeed::pinned(0));
            let mut p = Prover::new(b"trivial", Plain);
            crate::cs::send_commitment(&digests, &mut p);
            pcs.open(&pd, &(), batch, &[], &mut p);
            let mut v = Verifier::new(b"trivial", Native, ProofReader::new(p.log()));
            let cap = crate::cs::read_commitment(pcs.commitment_len(), &mut v)?;
            let k = v.constants();
            let elems: Vec<F128> = cap.get().iter().flat_map(|d| crate::channel::bytes_as_elements(d)).collect();
            let elems: Vec<_> = elems.into_iter().map(|x| k.constant(x)).collect();
            pcs.verify(&elems[..elems.len() - cut], &Sample::default(), &lift_batch(batch, &v), &mut v)?;
            v.finish()
        };
        run(&cells, &batch, 0).expect("the honest batch verifies");
        let mut bad = batch.clone();
        bad[1].value += F128::ONE;
        assert_eq!(run(&cells, &bad, 0).err(), Some(crate::VerifyError::Reject { at: "the trivial opening", index: 1 }), "a wrong value is refused");
        let mut moved = cells.clone();
        moved[13] += F128::ONE;
        assert_eq!(run(&moved, &batch, 0).err(), Some(crate::VerifyError::Reject { at: "the trivial opening", index: 0 }), "other cells are refused");

        // Refused before a cell is read: a commitment of another length,
        // and a batch with a cell past the box.
        let short = run(&cells, &batch, 2);
        assert!(matches!(short, Err(VerifyError::Setup(ref s)) if s.starts_with("a commitment of")), "{short:?}");
        let past = Constraint { rank1: None, cells: vec![(grid.packed_len(), CellShape::Field, F128::ONE)], value: F128::ZERO, tensors: Vec::new() };
        let off = run(&cells, &[past], 0);
        assert!(matches!(off, Err(VerifyError::Setup(_))), "a cell past the box: {off:?}");
    }
}
