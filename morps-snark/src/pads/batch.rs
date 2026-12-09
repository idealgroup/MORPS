use super::*;

/// What the pure-pad batch is built from (`docs/zk-pads.md` §5.6), in the
/// value ring of the side building it (field elements at the prover, nodes
/// on a recording).
pub(super) struct BatchClaims<V> {
    /// The lincheck's point.
    pub(super) r: Vec<V>,
    /// The evaluation claim's in-cell weights (the eq table of the point's
    /// in-cell half), and its value: the evaluation as sent, `x_e`.
    pub(super) eval: (Vec<V>, V),
    /// Each block claim's point and its value as sent, `φ`.
    pub(super) blocks: Vec<(Vec<V>, V)>,
    /// `K₁`, `K₂`, their slots the level's (`Slot::Msg(t)`, `t` global).
    pub(super) rows: Vec<Affine<V>>,
    /// The hidden half's point `r′` and `y_hid` as sent.
    pub(super) hidden: (Vec<V>, V),
}

/// **The level's batch, in wire order** (`docs/zk-pads.md` §5.6): the
/// evaluation claim (the rank-1 eq tensor on the witness bits, plus the
/// evaluation's pad at coefficient one, equal to `x_e`); one block claim a
/// statement claim (the block's field tensor plus `φ`'s pad, equal to `φ` as
/// sent); `K₁` and `K₂` (row cells on the system pads); the hidden half (a
/// field tensor a placed run of `u_hid`, plus `h_y`, equal to `y_hid` as
/// sent). The pads' cells exist only where the mode commits them: under the
/// clear twin every pad term is gone and the hidden claim reads the block
/// alone. Five application constraints for a level without statement
/// claims; the opening adds its own mask constraints.
pub(super) fn opening_batch<M: Draw, V: Arith>(grid: &Grid, shape: &LevelShape, c: BatchClaims<V>) -> Result<Vec<Constraint<V>>, String> {
    let lay = &shape.layout;
    let BatchClaims { r, eval: (weights, x_e), blocks, rows, hidden: (r_hid, y_hid) } = c;
    if blocks.len() != shape.block_slots.len() || rows.len() != 2 {
        return Err(format!("the pure-pad batch: {} block claims and {} rows, the shape's {} and 2", blocks.len(), rows.len(), shape.block_slots.len()));
    }
    // A pad term on slot `t` at coefficient one, where the mode commits it.
    let pad = |t: u32| -> Result<Vec<(usize, V)>, String> {
        let cell = || lay.slot_cell(&Slot::Msg(t)).map(|e| (e, V::one())).ok_or_else(|| format!("B1: {:?}'s pad has no cell", Slot::Msg(t)));
        <M::Scale as sym::PadScale>::pad(cell).transpose().map(Vec::from_iter)
    };
    let field = |cells: Vec<(usize, V)>| cells.into_iter().map(|(i, g)| (i, CellShape::Field, g)).collect::<Vec<_>>();
    let mut batch = Vec::with_capacity(shape.n_app());
    let mut full = r;
    full.extend(lift_bits(lay.witness.base >> lay.nu_wit, grid.grid_bit_vars() - lay.nu_wit));
    let point = full.split_off(morps_field::LOG_PACKING);
    batch.push(Constraint::masked(point, weights, &pad(shape.eval_slot)?, x_e, grid)?);
    for ((point, value), &t) in blocks.into_iter().zip_eq(&shape.block_slots) {
        let n_block = lay.n_block;
        if n_block == 0 || 1usize << point.len() != n_block.next_power_of_two() {
            return Err(format!("a claim over {} coordinates on a statement block of {n_block} cells", point.len()));
        }
        let first = lay.z_cell(0).ok_or("a block claim with no block")?;
        batch.push(Constraint { rank1: None, cells: field(pad(t)?), tensors: vec![FieldTensor { first, point, coeff: V::one() }], value });
    }
    for row in &rows {
        batch.push(Constraint::from_row_by(row, |s| lay.slot_cell(s))?);
    }
    batch.push(Constraint { rank1: None, cells: field(pad(lay.y_slot())?), tensors: lay.hidden_tensors(grid, &r_hid), value: y_hid });
    Ok(batch)
}

/// The constant bits of `hi` over `n` coordinates, LSB-first.
fn lift_bits<V: Arith>(hi: usize, n: usize) -> impl Iterator<Item = V> {
    assert!(hi < 1usize << n, "the witness block is outside the grid cube");
    (0..n).map(move |b| if (hi >> b) & 1 == 1 { V::one() } else { V::zero() })
}
