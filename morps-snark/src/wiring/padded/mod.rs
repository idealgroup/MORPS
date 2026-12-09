//! A tape as a constraint system: the witness layout of
//! `docs/recursion.md` §2.2, extracted. A recursive prover needs a tape (a
//! graph of additions, multiplications and squarings whose checks must
//! vanish) as a constraint system over the child it verifies, and for a
//! padded child the sound statement is its compiled tape's padded meaning:
//! every relation a row over the child's committed slots, checked by the
//! parent through the SC consumer (`docs/recursion.md` §3).
//!
//! A child's verifier as its parent reads it (`docs/recursion.md` §2):
//! its compiled tape (`MORPSA20`, `docs/zk-pads.md` §12.2) under the
//! marks settled where its artifact is made ([`marks`]), as its shape
//! ([`plan`]: the layout of `z`, what a parent gathers a child's `z`
//! by), and as the parent's matrices `V` and `R` ([`Views`]), written in one
//! forward pass over its nodes ([`views`]) and checked against `z`
//! ([`holds`]). The witness `z` is six blocks ([`Block`], §2.2); every
//! product is a row of the parent's sumcheck and a cell only where the
//! artifact marks one (§2.4); the rows that must vanish are rows below the
//! gates (§2.3, [`Placement`]); a vector MLE is a parent scalar over a block
//! of rows ([`Role::VectorMle`], §2.5); a deferred evaluation's outputs are
//! `Z` cells and its operands a claim the parent owes ([`Plan::owed`],
//! §4.2).
use morps_core::F128;
use morps_core::absorb::Image;
use morps_core::artifact::Kinds;
use morps_core::claim::DeferredCall;
use morps_core::interp::Atoms;
use morps_core::leaf::LeafTable;
use morps_core::mle::log2_ceil;
use morps_core::sym::LinearMap;
use morps_core::trace::{Arg, Node, NodeId, Tape};
use morps_field::ELEM_BYTES;

// ------------------------------------------------------------ layout

/// One block of the witness `z` (`docs/recursion.md` §2.2). The order of the variants
/// is the order of the blocks in `z`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Block {
    /// The constant one: one cell, first.
    One,
    /// The committed cells: the product and tie cells (`docs/recursion.md` §2.4).
    Aux,
    /// The child's challenges, at their `SC.Challenges` elements
    /// ([`Placement`]).
    Ch,
    /// The child's sent messages, at their `SC.Messages` slots, every slot a
    /// cell ([`Placement`]).
    Msg,
    /// The outputs of the child's deferred evaluations.
    Z,
    /// The tape's inputs, then the scalars the parent supplies ([`PBlock`]).
    P,
}

impl Block {
    /// Every block, in the order they sit in `z`.
    pub const ALL: [Block; 6] = [Block::One, Block::Aux, Block::Ch, Block::Msg, Block::Z, Block::P];

    fn code(self) -> u64 {
        self as u64
    }

    fn from_code(c: u64) -> Block {
        Block::ALL[c as usize]
    }
}

/// One cell of `z`: a block and a position inside it ([`Self::block`],
/// [`Self::index`]), packed in a `u32`, the block in the top three bits. It
/// orders as the pair `(block, index)`.
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Col(u32);

impl Col {
    /// The bits of the position.
    const INDEX_BITS: u32 = 29;

    /// Cell `index` of block `block`.
    ///
    /// # Panics
    ///
    /// If `index` does not fit 29 bits: a block of `2^29` cells, which no
    /// system holds.
    pub fn new(block: Block, index: u32) -> Self {
        assert!(index >> Self::INDEX_BITS == 0, "masked wiring: cell {index} of {block:?} is past a block's 2^29 cells");
        Col(((block as u32) << Self::INDEX_BITS) | index)
    }

    /// The block.
    pub fn block(self) -> Block {
        Block::ALL[(self.0 >> Self::INDEX_BITS) as usize]
    }

    /// The position inside the block.
    pub fn index(self) -> u32 {
        self.0 & ((1 << Self::INDEX_BITS) - 1)
    }
}

/// As the pair it packs.
impl std::fmt::Debug for Col {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Col").field("block", &self.block()).field("index", &self.index()).finish()
    }
}

/// The width of each block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Widths {
    /// Gates.
    pub aux: u32,
    /// Challenges.
    pub ch: u32,
    /// Messages.
    pub msg: u32,
    /// Deferred evaluation outputs.
    pub z: u32,
    /// The inputs, parent scalars, flag and point cells.
    pub p: PBlock,
}

/// **The `P` block's layout** (`docs/recursion.md` §3.2): the tape's inputs
/// (its key's and its parameters', public, then its state's), the parent
/// scalars, the validity
/// flag and the point cells, in that order, as the builder made them
/// ([`plan`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PBlock {
    /// The tape's inputs.
    pub inputs: u32,
    /// The parent scalars, in call order.
    pub scalars: u32,
    /// The validity flag's cells: one once decided, none before.
    pub live: u32,
    /// The point cells ([`Plan::points`]).
    pub points: u32,
}

impl PBlock {
    /// The cells.
    pub fn width(&self) -> u32 {
        self.inputs + self.scalars + self.live + self.points
    }

    /// The public cells, first: the key's and the parameters', which the
    /// parent's public input sets (§7, `docs/network-parameters.md` §3.1).
    /// The rest the parent commits.
    pub fn public(&self) -> u32 {
        self.inputs.min(morps_core::channel::KEY_ELEMS as u32) + self.params()
    }

    /// The parameter inputs, between the key's and the state's
    /// ([`morps_core::channel::n_params`]).
    pub fn params(&self) -> u32 {
        morps_core::channel::n_params(self.inputs) as u32
    }

    /// Whether the inputs are a public item with a state: the key's, the
    /// parameters' and the state's.
    pub fn stated(&self) -> bool {
        self.inputs as usize >= morps_core::channel::public_elems(0)
    }

    /// Parent scalar `i`'s cell.
    pub fn scalar(&self, i: u32) -> u32 {
        self.inputs + i
    }

    /// The validity flag's cell.
    pub fn flag(&self) -> u32 {
        self.inputs + self.scalars
    }

    /// Point cell `j`'s cell.
    pub fn point(&self, j: u32) -> u32 {
        self.flag() + self.live + j
    }
}

impl Widths {
    /// The width of block `b`.
    pub fn of(&self, b: Block) -> u32 {
        match b {
            Block::One => 1,
            Block::Aux => self.aux,
            Block::Ch => self.ch,
            Block::Msg => self.msg,
            Block::Z => self.z,
            Block::P => self.p.width(),
        }
    }

    /// Where block `b` starts in `z`.
    pub fn offset(&self, b: Block) -> u32 {
        Block::ALL.iter().take_while(|x| **x != b).map(|x| self.of(*x)).sum()
    }

    /// The index of cell `c` in `z`.
    pub fn at(&self, c: Col) -> u32 {
        self.offset(c.block()) + c.index()
    }

    /// The length of `z`.
    pub fn len(&self) -> u32 {
        Block::ALL.iter().map(|b| self.of(*b)).sum()
    }

    /// Never true: `z` always holds the constant one.
    pub fn is_empty(&self) -> bool {
        false
    }

    /// Where a cell of the `One`, `Z` or `P` block sits among the field
    /// blocks (`docs/recursion.md` §3.2): the committed block holds `Z`,
    /// then the committed `P` cells; the public block the one, then the
    /// public `P` cells ([`PBlock::public`]); each in `P` order.
    ///
    /// # Panics
    ///
    /// On a cell of another block.
    pub fn field_cell(&self, c: Col) -> FieldCell {
        let public = self.p.public();
        match c.block() {
            Block::One => FieldCell::Public(0),
            Block::Z => FieldCell::Committed(c.index()),
            Block::P if c.index() < public => FieldCell::Public(1 + c.index()),
            Block::P => FieldCell::Committed(self.z + c.index() - public),
            b => panic!("padded wiring: a {b:?} cell is in no field block"),
        }
    }

    /// Cells of the committed block: `Z`, then the committed `P` cells.
    pub fn n_committed(&self) -> u32 {
        self.z + self.p.width() - self.p.public()
    }

    /// Cells of the public block: the one, the public `P` cells (the key's
    /// and the parameters'), and the parent's own state beside a key.
    pub fn n_public(&self) -> u32 {
        let own = if self.p.stated() { morps_core::channel::STATE_ELEMS as u32 } else { 0 };
        1 + self.p.public() + own
    }

    /// **`R`'s column elements at `z`** ([`RestShape`]): `Msg` cell `e` at
    /// element `e`, `Ch` cell `e` at `2^lg_msg + e`, the one, `Z` and `P`
    /// at their places in the committed and public blocks
    /// ([`Self::field_cell`]), the parent's own state `own` in the public
    /// block, and tie `t` at the tie block's `t` (`ties`, the SC
    /// consumer's `eq(τ_tie, t)`).
    ///
    /// # Panics
    ///
    /// If `shape` does not hold a block of these widths.
    pub fn elements(&self, shape: &RestShape, z: &[F128], ties: &[F128], own: &[F128; morps_core::channel::STATE_ELEMS]) -> Vec<F128> {
        let mut out = vec![F128::ZERO; 1usize << shape.nu_elems()];
        let at = shape.tie_at() as usize;
        out[at..at + ties.len()].copy_from_slice(ties);
        let block = |b: Block| {
            let at = self.offset(b) as usize;
            &z[at..at + self.of(b) as usize]
        };
        for (i, &s) in own.iter().enumerate().filter(|_| self.p.stated()) {
            out[shape.own(i as u32).expect("the public block holds the state") as usize] = s;
        }
        out[..self.msg as usize].copy_from_slice(block(Block::Msg));
        let ch = 1usize << shape.lg_msg;
        out[ch..ch + self.ch as usize].copy_from_slice(block(Block::Ch));
        for b in [Block::One, Block::Z, Block::P] {
            for i in 0..self.of(b) {
                let c = Col::new(b, i);
                let e = match self.field_cell(c) {
                    FieldCell::Committed(k) => shape.field(k),
                    FieldCell::Public(k) => shape.public(k),
                }
                .expect("the shape holds every field cell");
                out[e as usize] = z[self.at(c) as usize];
            }
        }
        out
    }
}

/// Which view of the system a matrix is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum View {
    /// Left operands of the gates.
    A,
    /// Right operands of the gates.
    B,
    /// The rows' linear parts: a product cell's own cell, on its row.
    C,
    /// **The ties** (`docs/recursion.md` §2.4): row `j`'s
    /// coefficient in each tie, over the tie index. It reads no cell: `V`
    /// holds none of it, and `R` holds it over its tie block, where the
    /// SC consumer's short sumcheck reads `eq(τ_tie, ·)`.
    M,
}

use morps_core::leaf::Role;

/// **Where a point cell's value is read** in its child's run
/// ([`Plan::points`]): a node, a call's output or a challenge.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Source {
    /// A node's value.
    Node(NodeId),
    /// Output `.1` of call `.0`.
    Out(u32, u32),
    /// Challenge `j`.
    Ch(u32),
}

// ------------------------------------------------------------ forms

use morps_core::forms::{Form, Key};

/// A column's key at a Frobenius power: block, index and power, ordered as
/// [`Col`] then power (`morps_core::forms::Key`).
fn key(col: Col, frob: u8) -> Key {
    (col.block().code() << 40) | ((col.index() as u64) << 8) | frob as u64
}

fn unkey(k: Key) -> (Col, u8) {
    (Col::new(Block::from_code(k >> 40), ((k >> 8) & 0xFFFF_FFFF) as u32), (k & 0xFF) as u8)
}

mod app;
mod pass;
mod plan;
pub use pass::{Settled, linear_maps, marks, views};
pub use plan::{Coord, Plan, PlanCall, RowCounts, holds, nu_view_with, plan, reached, vblock_bases};
mod placement;
mod views;

#[cfg(test)]
mod tests;

pub use app::{AppEntry, AppRead, AppRows, AppTerm, Atom};
pub use placement::AppBlocks;
pub use placement::{FieldCell, Placement, RestShape};
pub use views::{Conjugates, Views, ViewsBits};
