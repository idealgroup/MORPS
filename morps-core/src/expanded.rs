//! **An expanded evaluation**, a formula (`docs/pcs-verifier-artifact.md`
//! §10.9, `crate::sym::Formula`): blocks of `Affine` maps the selector's
//! accessors state, read at the call's points. Every reader runs
//! `ExpandedCall::eval` over the values it computes with; a
//! recording records what it computes as the tape's nodes.
//!
//! [`Expanded`] is the formula: the call ([`ExpandedCall`]: the blocks' rows
//! and columns, and the reading) and each block's nodes.

use morps_field::ZipEq;

use morps_cart::affine::Ops;

#[cfg(test)]
use crate::F128;

/// What an [`ExpandedCall`] returns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reading {
    /// Every block at the shared row point and its own column point: `B`
    /// outputs.
    Blocks,
    /// A weight: the blocks scaled and summed, at each output's points.
    Weight(Vec<Output>),
}

/// One output of a weight: the sum of the weight at `free` points the call
/// takes as inputs and at the fixed `cells`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Output {
    /// How many row points of the inputs it sums, `f_j`.
    pub free: usize,
    /// The constant rows it sums, each below `2^{ν_rows}`.
    pub cells: Vec<u64>,
}

/// **One `level.expanded_mle` call**: the stack's rows and the blocks'
/// columns, and the reading.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpandedCall {
    /// Every block's row width, `ν_rows`.
    pub rows: usize,
    /// Block `b`'s column width, `c_b`.
    pub cols: Vec<usize>,
    /// What it returns.
    pub reading: Reading,
}

impl ExpandedCall {
    /// Its input count: the row points, the column points and, for a
    /// weight, one scale a block.
    pub fn inputs(&self) -> usize {
        let y: usize = self.cols.iter().sum();
        match &self.reading {
            Reading::Blocks => self.rows + y,
            Reading::Weight(outs) => outs.iter().map(|o| o.free).sum::<usize>() * self.rows + y + self.cols.len(),
        }
    }

    /// Its output count.
    pub fn outputs(&self) -> usize {
        match &self.reading {
            Reading::Blocks => self.cols.len(),
            Reading::Weight(outs) => outs.len(),
        }
    }

    /// **The call's outputs** from its inputs, in `e`'s values (the module
    /// header): every reader's one function.
    ///
    /// # Panics
    ///
    /// If `ins` is not [`Self::inputs`] long.
    fn eval<V: Clone, O: Ops<V>>(&self, e: &Own<'_, O>, ins: &[V]) -> Vec<V> {
        assert_eq!(ins.len(), self.inputs(), "level.expanded_mle: the inputs are not the param's");
        let (points, mut rest) = match &self.reading {
            Reading::Blocks => ins.split_at(self.rows),
            Reading::Weight(outs) => ins.split_at(outs.iter().map(|o| o.free).sum::<usize>() * self.rows),
        };
        let ys: Vec<&[V]> = self
            .cols
            .iter()
            .map(|&c| {
                let (y, r) = rest.split_at(c);
                rest = r;
                y
            })
            .collect();
        match &self.reading {
            Reading::Blocks => ys.iter().enumerate().map(|(b, y)| e.block(b, points, y)).collect(),
            Reading::Weight(outs) => {
                let scales = rest;
                let mut x = points.chunks(self.rows.max(1));
                outs.iter()
                    .map(|o| {
                        let xs: Vec<&[V]> = (0..o.free).map(|_| if self.rows == 0 { &points[..0] } else { x.next().expect("counted") }).collect();
                        let ar = e.o;
                        ys.iter().zip_eq(scales).enumerate().fold(ar.zero(), |acc, (b, (y, w))| {
                            let mut v: Option<V> = None;
                            let mut put = |t: V| {
                                v = Some(match v.take() {
                                    Some(a) => ar.add(&a, &t),
                                    None => t,
                                })
                            };
                            for xi in &xs {
                                put(e.block(b, xi, y));
                            }
                            for &c in &o.cells {
                                put(e.at_cell(b, c, y));
                            }
                            match v {
                                Some(v) => ar.add(&acc, &ar.mul(w, &v)),
                                None => acc,
                            }
                        })
                    })
                    .collect()
            }
        }
    }
}

/// **One expanded evaluation as a formula** (`docs/pcs-verifier-artifact.md`
/// §10.9): the call, and each block's `Affine` nodes as the accessors state
/// them; `ExpandedCall::eval` reads them, a block at a point by each
/// node's walk and at a cell by its entries on the cell's row.
pub struct Expanded {
    /// The call.
    pub call: ExpandedCall,
    /// Each block's nodes, summed.
    blocks: Vec<Vec<Node>>,
}

/// **One node of a block**: its `Affine` map, its walk's transition table
/// built once and its entries sorted by row once a cell is
/// asked of it, both shared by the node's clones; whoever holds the map
/// holds the node (`morps_iop::keccak::region::Accessor`).
#[derive(Clone)]
pub struct Node(std::sync::Arc<OwnNode>);

struct OwnNode {
    node: morps_cart::affine::AffineNode,
    entries: std::sync::OnceLock<Vec<(u64, u64)>>,
}

impl Node {
    /// The node of `map`, nothing recorded yet.
    pub fn new(map: morps_cart::affine::Affine) -> Self {
        Self(std::sync::Arc::new(OwnNode { node: morps_cart::affine::AffineNode::new(map), entries: std::sync::OnceLock::new() }))
    }
}

impl Expanded {
    /// The call over blocks of these nodes, each over `call.rows` row bits
    /// and its block's columns.
    ///
    /// # Panics
    ///
    /// If the blocks are not the call's.
    pub fn new(call: ExpandedCall, blocks: Vec<Vec<Node>>) -> Self {
        assert_eq!(blocks.len(), call.cols.len(), "level.expanded_mle: one block a column width");
        Self { call, blocks }
    }
}

/// What an expanded call computes with: `o`'s arithmetic, and an
/// [`Expanded`]'s blocks in its values.
struct Own<'a, O> {
    o: &'a O,
    blocks: &'a [Vec<Node>],
    rows: usize,
}

impl<O> Own<'_, O> {
    /// Block `b` at `(x, y)`, `x` over the rows and `y` over its columns.
    fn block<R: Clone>(&self, b: usize, x: &[R], y: &[R]) -> R
    where
        O: Ops<R>,
    {
        let o = self.o;
        self.blocks[b].iter().fold(o.zero(), |acc, n| o.add(&acc, &n.0.node.mle_in(o, x, y)))
    }
    /// Block `b` at the constant row `cell` and the column point `y`.
    fn at_cell<R: Clone>(&self, b: usize, cell: u64, y: &[R]) -> R
    where
        O: Ops<R>,
    {
        let o = self.o;
        assert!(cell >> self.rows == 0, "level.expanded_mle: cell {cell} past the rows");
        let mut acc = o.zero();
        for n in &self.blocks[b] {
            let entries = n.0.entries.get_or_init(|| {
                let mut e: Vec<(u64, u64)> = n.0.node.map.entries().collect();
                e.sort_unstable();
                e
            });
            let from = entries.partition_point(|&(r, _)| r < cell);
            for &(_, col) in entries[from..].iter().take_while(|&&(r, _)| r == cell) {
                let eq = (0..y.len()).map(|k| if (col >> k) & 1 == 1 { y[k].clone() } else { o.add(&o.one(), &y[k]) });
                let term = eq.reduce(|a, f| o.mul(&a, &f)).unwrap_or_else(|| o.one());
                acc = o.add(&acc, &term);
            }
        }
        acc
    }
}

impl crate::sym::Formula for Expanded {
    fn name(&self) -> &'static str {
        "level.expanded_mle"
    }
    fn eval<R: Clone, O: Ops<R>>(&self, o: &O, inputs: &[R]) -> Vec<R> {
        self.call.eval(&Own { o, blocks: &self.blocks, rows: self.call.rows }, inputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use morps_cart::affine::{Affine, AffineMap, Field, Native};

    /// **A block is its maps**: a call of three blocks, one of two nodes,
    /// read at a point is each block's maps' walks summed, and at a cell
    /// each map's eq at the entries on the cell's row; a weight is the
    /// scaled sum the reading states.
    #[test]
    fn an_expanded_call_reads_its_blocks() {
        let m = |off: usize, fields: Vec<Field>| Affine::Map(AffineMap::new(6, off, fields).unwrap());
        let blocks = [
            vec![m(1, vec![Field::new(2, 3, 5), Field::new(1, 2, 1)])],
            vec![m(0, vec![Field::new(3, 7, 2)]), m(20, vec![Field::new(3, 5, 1)])],
            vec![m(3, vec![Field::new(1, 2, 9)])],
        ];
        let cols = vec![3, 3, 1];
        let point = |seed: u128, n: usize| (0..n as u128).map(|k| F128::from_u128((seed * 0x9E37_79B9 + k * 0xD1B5) << 7 | 3)).collect::<Vec<_>>();
        let x = point(5, 6);
        let ys: Vec<Vec<F128>> = cols.iter().enumerate().map(|(b, &c)| point(b as u128 + 9, c)).collect();
        let at = |b: usize, x: &[F128]| blocks[b].iter().fold(F128::ZERO, |a, n| a + morps_cart::affine::eval(&Native, n, x, &ys[b]));
        let bits = |c: u64| (0..6).map(|k| if (c >> k) & 1 == 1 { F128::ONE } else { F128::ZERO }).collect::<Vec<_>>();
        let nodes = || blocks.iter().map(|b| b.iter().cloned().map(Node::new).collect()).collect();
        let f = Expanded::new(ExpandedCall { rows: 6, cols: cols.clone(), reading: Reading::Blocks }, nodes());
        let ins: Vec<F128> = x.iter().chain(ys.iter().flatten()).copied().collect();
        assert_eq!(crate::sym::Formula::eval(&f, &Native, &ins), (0..3).map(|b| at(b, &x)).collect::<Vec<_>>());
        let w = point(77, 3);
        let reading = Reading::Weight(vec![Output { free: 1, cells: vec![] }, Output { free: 0, cells: vec![3, 41, 63] }]);
        let f = Expanded::new(ExpandedCall { rows: 6, cols, reading }, nodes());
        let ins: Vec<F128> = x.iter().chain(ys.iter().flatten()).chain(&w).copied().collect();
        let want = vec![
            (0..3).fold(F128::ZERO, |a, b| a + w[b] * at(b, &x)),
            (0..3).fold(F128::ZERO, |a, b| a + w[b] * [3u64, 41, 63].iter().fold(F128::ZERO, |s, &c| s + at(b, &bits(c)))),
        ];
        assert_eq!(crate::sym::Formula::eval(&f, &Native, &ins), want);
    }
}
