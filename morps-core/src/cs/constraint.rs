//! What a PCS opens: a [`Constraint`] of a rank-1 part, named cells, field
//! tensors and a value, over the witness's box ([`Grid`];
//! `docs/pcs-interface.md` §2).

use super::LinearClaim;
use super::grid::Grid;
use crate::F128;
use crate::sym::Arith;
use morps_field::PACKING;

/// The rank-1 part of a [`Constraint`]: cell `(x, c)` gets the slot vector
/// `eq(point[cbits..], x)·eq(point[..cbits], c)·weights`,
/// `cbits = grid.log_wit_cols`. Rank 1 across the (cell | slot) cut, which
/// an opening's fast paths and succinct terminal use.
///
/// The point is over the box, `[cols ‖ rows]` ([`Grid`]); the claim's MLE is
/// the zero-extended box's. Batching powers are folded into `weights`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rank1<V = F128> {
    /// Evaluation point over the grid's cells, `[cols ‖ rows]`, LSB-first, in
    /// the value ring (on a tape it is nodes).
    pub point: Vec<V>,
    /// The `w` slot weights, likewise.
    pub weights: Vec<V>,
}

/// How a named cell enters a constraint: through its bits, with slot
/// weights a vector the shape fixes scaled by one coefficient, or whole, as
/// one field element scaled by the coefficient.
///
/// Splitting shape from coefficient lets the terminal weight take the
/// coefficients as values (`docs/recursion.md` §11). A whole cell
/// (`docs/zk-lincheck.md` §3.1) has no slot weights; its weight is the
/// coefficient.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CellShape {
    /// A vector the shape fixes, `w` entries ([`Constraint::fits`] checks the
    /// count). Bit-weighted, so `P`-rows only: an `Explicit` cell on an
    /// `L`-row is refused.
    Explicit(Box<[F128]>),
    /// The cell as a whole field element, weight `coeff`
    /// (`docs/zk-lincheck.md` §3.2).
    Field,
    /// A cell of one of `P̂`'s rows (`docs/recursion.md` §2.5): a
    /// [`Field`](CellShape::Field) cell to the prover. The verifier does not
    /// evaluate it; it takes the batch's contraction of every such cell as one
    /// leaf output (`pcs.p_hat`, `morps_artifact::leaf::PHat`).
    Row,
}

impl CellShape {
    /// Whether the cell is read whole ([`Field`](CellShape::Field) or
    /// [`Row`](CellShape::Row)); every bit-weighted path skips these.
    pub fn is_field(&self) -> bool {
        matches!(self, CellShape::Field | CellShape::Row)
    }

    /// The cell's slot weights at this coefficient.
    ///
    /// # Panics
    ///
    /// On a cell read whole ([`Self::is_field`]), which has none.
    pub fn weights(&self, coeff: F128) -> Vec<F128> {
        match self {
            CellShape::Explicit(w) => {
                assert_eq!(w.len(), PACKING, "an Explicit cell carries 128 slot weights");
                w.iter().map(|x| *x * coeff).collect()
            }
            CellShape::Field | CellShape::Row => panic!("a field cell has no slot weights"),
        }
    }
}

/// The claim a PCS opens: a rank-1 part ([`Rank1`]), a sparse part
/// (named cells, each bit-weighted or read whole), field tensors
/// ([`FieldTensor`]), and the value they sum to. [`super::evaluate`] is the
/// definition.
///
/// ```text
/// Σ_{x,c,u} rank1(x, c)[u]·bit_u(cell(x, c))
///   + Σ_{(y, shape, g) ∈ cells, shape bit-weighted} Σ_u shape.weights(g)[u]·bit_u(cell y)
///   + Σ_{(y, Field, g) ∈ cells} g·cell y                                =   value
/// ```
///
/// (plus each tensor's `coeff·Σ_c eq(point, c)·cell(first + c)`). The
/// constructors write each species down:
///
/// | what | rank-1 part | cells |
/// |---|---|---|
/// | [`Constraint::linear`]: an evaluation claim | the claim | none |
/// | [`Constraint::masked`]: a padded evaluation's handover | the witness claim | one [`Field`](CellShape::Field) cell per pad |
/// | [`Constraint::from_row_by`]: a row of the system | none | one [`Row`](CellShape::Row) cell per named slot |
///
/// A field-linear row states its slots as whole cells, so the bit machinery
/// serves only claims about bits. Cells may repeat; every consumer
/// accumulates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Constraint<V = F128> {
    /// The rank-1 term, when there is one.
    pub rank1: Option<Rank1<V>>,
    /// The sparse term: `(flat cell index, how its weights are built, the
    /// coefficient)`. The index is `y = x·wit_cols + c`; the weights are
    /// [`CellShape::weights`] of the shape and coefficient.
    pub cells: Vec<(usize, CellShape, V)>,
    /// The right-hand side, batching powers folded in, in the value ring `V`:
    /// the one field the verifier's arithmetic touches.
    pub value: V,
    /// The field tensors ([`FieldTensor`]); nonempty only on a claim on a
    /// statement's committed block (`docs/recursion.md` §3.6).
    pub tensors: Vec<FieldTensor<V>>,
}

/// A field tensor: an aligned block of `2^k` field cells read at `point`
/// (`k` coordinates, LSB-first, cell `first + c` at `c`), scaled by
/// `coeff` (`docs/recursion.md` §3.6).
///
/// It is `2^k` field cells of coefficient `coeff·eq(point, c)`, a tensor a
/// sumcheck-based opening evaluates succinctly. `first` is box-stride, as a
/// named cell's index is; a PCS may refuse a block its own matrix splits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FieldTensor<V = F128> {
    /// The block's first cell, box-stride.
    pub first: usize,
    /// The point, LSB-first over the block's `k` coordinates.
    pub point: Vec<V>,
    /// The coefficient.
    pub coeff: V,
}

/// A rank-1 term's fold, from the reduction that stated it: a prover hint to
/// [`Pcs::open`](super::Pcs::open), never on the wire, which a PCS may
/// ignore (`docs/pcs-interface.md` §2).
///
/// `residual[j] = Σ_{x,c} eq(point[cbits..], x)·eq(point[..cbits], c)
/// ·bit_j(cell(x, c))` over the box, one entry per packing slot, for the
/// rank-1 term of batch constraint `at` (`morps_sumcheck::linrows::Kept`
/// supplies it).
#[derive(Clone, Copy, Debug)]
pub struct Folded<'a> {
    /// The batch index of the constraint whose rank-1 term was folded.
    pub at: usize,
    /// The fold, `w` slots.
    pub residual: &'a [F128],
}

/// Lift a field-valued batch into a verifier's domain
/// ([`crate::sym::Domain::lift`]), for an opening's verifier. Test-only
/// (`docs/transcript.md` §4.1): a value lifted from outside is fixed by
/// nothing but the test's own transcript, so only a test may hand one to a
/// verifier.
#[cfg(any(test, feature = "testing"))]
pub fn lift_batch<D: crate::sym::Domain>(cs: &[Constraint<F128>], v: &crate::channel::Verifier<D>) -> Vec<Constraint<D::Val>> {
    cs.iter().map(|c| c.clone().map(|x| v.lift(x))).collect()
}

impl<V: Arith> Constraint<V> {
    /// What a padded evaluation hands over (`docs/zk-pads.md`): an
    /// evaluation term plus one coefficient per committed pad cell, each
    /// named as a [`CellShape::Field`] cell. Both are already batched by the
    /// caller.
    ///
    /// The field cells have no slot weights, so the constraint stays rank 1
    /// across the cell/slot cut however many pads there are. In the
    /// verifier's value ring: a recording builds it from nodes.
    pub fn masked(point: Vec<V>, weights: Vec<V>, cells: &[(usize, V)], value: V, grid: &Grid) -> Result<Self, String> {
        let rank1 = Rank1 { point, weights };
        rank1.check(grid)?;
        Ok(Self {
            rank1: Some(rank1),
            cells: cells.iter().filter(|(_, a)| !a.is_zero()).map(|(idx, a)| (*idx, CellShape::Field, a.clone())).collect(),
            value,
            tensors: Vec::new(),
        })
    }

    /// A row as a constraint over any placement: `element` is the committed
    /// element holding a slot's value, `None` for a slot nothing places.
    ///
    /// # Errors
    ///
    /// A row naming a slot `element` does not place (B1).
    pub fn from_row_by(row: &crate::sym::Affine<V>, element: impl Fn(&crate::sym::Slot) -> Option<usize>) -> Result<Self, String> {
        let mut cells = Vec::with_capacity(row.linear_part().len());
        for (slot, coeff) in row.linear_part() {
            // A slot's element is its cell (`docs/packing-field.md` §2).
            // **B1** (`docs/verifier-artifact-format.md` §11): a slot the
            // layout does not place — an artifact's layout is the key's,
            // not this walk's — is a refusal, not a panic.
            let idx = element(slot).ok_or_else(|| format!("B1: row references slot {slot:?} with no committed cell"))?;
            cells.push((idx, CellShape::Row, coeff.clone()));
        }
        Ok(Self { rank1: None, cells, value: row.constant_part().clone(), tensors: Vec::new() })
    }
}

impl<V> Constraint<V> {
    /// The same constraint over another value type, every value mapped (a
    /// verifier's fixed values read out for its prover's mirror).
    pub fn map<W>(self, f: impl Fn(V) -> W) -> Constraint<W> {
        Constraint {
            rank1: self.rank1.map(|r| Rank1 { point: r.point.into_iter().map(&f).collect(), weights: r.weights.into_iter().map(&f).collect() }),
            cells: self.cells.into_iter().map(|(i, s, g)| (i, s, f(g))).collect(),
            value: f(self.value),
            tensors: self
                .tensors
                .into_iter()
                .map(|t| FieldTensor { first: t.first, point: t.point.into_iter().map(&f).collect(), coeff: f(t.coeff) })
                .collect(),
        }
    }

    /// **The constraint's shape against the box** (`docs/pcs-interface.md`
    /// §2): every named cell inside it, a cell read through its bits on a
    /// `P`-row (isolation by alphabet, `docs/packing-field.md` §2), an
    /// `Explicit` cell's 128 slot weights, every tensor block inside the box,
    /// and the rank-1 point's coordinates ([`Rank1::check`]). What a PCS
    /// refuses of its own matrix besides is its own.
    ///
    /// # Errors
    ///
    /// The first of these that fails.
    pub fn fits(&self, grid: &Grid) -> Result<(), String> {
        let n_cells = grid.rows() << grid.log_wit_cols;
        for (idx, shape, _) in &self.cells {
            let idx = *idx;
            if idx >= n_cells {
                return Err(format!("constraint cell {idx} outside the {n_cells}-cell grid"));
            }
            if !shape.is_field() && grid.cell(idx).0 >= grid.p_rows {
                return Err(format!(
                    "bit-weighted cell {idx} is on an L-row (isolation by \
                     alphabet): a cell read through its bits must be in the \
                     {} P-rows",
                    grid.p_rows
                ));
            }
            if let CellShape::Explicit(w) = shape
                && w.len() != PACKING
            {
                return Err(format!("an Explicit cell has {} slot weights, not {PACKING}", w.len()));
            }
        }
        for t in &self.tensors {
            if t.point.len() >= usize::BITS as usize - 1 || t.first + (1usize << t.point.len()) > n_cells {
                return Err(format!("a field tensor over 2^{} cells from cell {} is outside the grid", t.point.len(), t.first));
            }
        }
        if let Some(r1) = &self.rank1 {
            r1.check(grid)?;
        }
        Ok(())
    }
}

impl Constraint<F128> {
    /// An ordinary [`LinearClaim`]: pure rank 1, no cells. The grid fixes the
    /// point's coordinate count.
    pub fn linear(claim: &LinearClaim, grid: &Grid) -> Result<Self, String> {
        let rank1 = Rank1 { point: claim.point.clone(), weights: claim.weights.clone() };
        rank1.check(grid)?;
        Ok(Self { rank1: Some(rank1), cells: Vec::new(), value: claim.value, tensors: Vec::new() })
    }
}

impl<V> Rank1<V> {
    /// The point's coordinate count and the 128 slots, against the grid.
    ///
    /// # Errors
    ///
    /// A point of another length, or another slot count.
    pub fn check(&self, grid: &Grid) -> Result<(), String> {
        let n_pt = grid.log_wit_cols + grid.log_row_cube();
        if self.point.len() != n_pt {
            return Err(format!("constraint point has {} coordinates, geometry needs {n_pt}", self.point.len()));
        }
        if self.weights.len() != PACKING {
            return Err(format!("weights must have {PACKING} slots"));
        }
        Ok(())
    }
}
