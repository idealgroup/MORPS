//! The layout of the hash tables: which tile of the `Hashes = Y` /
//! `Preimages` columns lives at which cells, and the [`Accessor`]s each
//! tile decomposes into (`docs/recursion.md` §1.1;
//! `docs/hash-layout.md` §7). The placement is `docs/hash-function.md`
//! §4.1's: 128 payload bytes per rate block from byte 0 of block 0, lane 16
//! a side channel, every item lane-aligned from slot 0, no item run
//! wrapping into the next block.
//!
//! Every tile ([`TileSpec`], named by a [`Reads`] field) is addressed by
//! its local coordinates, blocks in this order and LSB-first inside a
//! block:
//!
//! | tile | coordinates | extents |
//! | --- | --- | --- |
//! | `Path.Hashes`, `Path.Preimages.left`, `.right` | `(bit, level, query)` | `256`, `path_levels`, `queries` |
//! | `Path.Children` | `(bit, level, query)` | `256`, levels `[1, path_levels)`, `queries` |
//! | `SC.Messages` | `(bit, element, block)` | `128`, `8`, transcript blocks |
//! | `SC.Challenges` | `(bit, block)` | `256`, transcript blocks |
//! | `SC.Accs`, `SC.Digests` | `(bit, block)` | `256`, the blocks `j ≥ 1` that open a call |
//! | `PCS.Cols` | `(bit, element, query)` | `128`, `committed_rows`, `queries` |
//! | `PCS.Caps` | `(bit, entry)` | `256`, `2^cap_depth` |
//! | `PCS.Row` | `(bit, element)` | `128`, `K` = the row's length |
//! | `PCS.Sel` | `(bit, query)` | `log₂ n + lg K` = a position's bits and the child's, `t` = the query squeezes |
//! | `Leaf.Hashes` | `(bit, query)` | `256`, `queries` |
//! | `App.Preimages`, `App.Digests` | `(bit, hash)` | `2^10` or `256`, the application's hashes ([`HashLayout::with_application`]) |
//! | `App.ChildState` | `(bit)` | `256`, one a group ([`HashLayout::stacked`]) |
//!
//! With `K > 1` children ([`Walk::arity`],
//! `docs/recursion.md` §10.1) every tile gains the child as its
//! top `⌈log₂ K⌉` coordinates: one instance of stride on a transcript tile,
//! `queries` queries on a path, leaf or column tile. Node `(level d,
//! query q)` is hash `path_levels · q + d`, the steering's own order
//! (`crate::lookup_encode::steering`). `Path.Children` is `Path.Hashes`
//! one hash back along the level axis, and `SC.Digests` is `SC.Accs`'
//! box one block back on `Hashes`: the lifted tiles ([`HashLayout::lift`]).
//!
//! A region's map is affine in stretches, broken only where a run of rate
//! bits crosses lane 4, 10 or 15 (cells 320 → 512 and so on); a ragged
//! item count adds a second range on the block axis. So a `Tile` is a sum of
//! `Part`s over one local space and one in-block cell map.
//! [`HashLayout::cells`] is the specification and [`HashLayout::pieces`]
//! the derived accessors. Every number a tile is cut from is read off the
//! child's tape by the hash walk ([`HashLayout::of_query`],
//! `docs/lowering.md` §4, §8): the classes and the path from its query
//! set ([`QuerySet`], [`crate::keccak::classes::of`]), and a
//! transcript operand's tile from its [`Run`] on the transcript's image
//! (`docs/recursion.md` §11, `docs/lowering.md` §4.2 T1, T2);
//! [`HashLayout::expressible`] decides the tiles that can be missing.

use std::ops::Range;

use morps_core::absorb::{self, Image};
use morps_core::channel::Cap as CapMsg;
use morps_core::channel::Message;
use morps_core::mle::log2_ceil;
use morps_core::query::{BitsOf, QuerySet, ZeroBits};
use morps_core::trace::{Event, Tape};
use morps_core::transcript::Keyed;
use morps_field::ELEM_BYTES;
#[cfg(any(test, feature = "testing"))]
use {morps_core::F128, morps_core::sym::Arith, morps_field::ZipEq, morps_field::eq_table};

use super::{Accessor, Field};
use crate::keccak::cart::MerkleDims;
use crate::keccak::classes::{APP_PAYLOAD, APPLICATION, LEAVES, PATH_NODES, TRANSCRIPT};
use crate::keccak::layout::{BLOCK_CELLS, STATE_VARS, rate_bit_cell};
use crate::keccak::sponge::Layout;
use morps_hash::DIGEST_BITS;
use morps_hash::MESSAGE_RATE;

/// Rate byte a node preimage's left half starts at: `hash_node` absorbs
/// `left(32) ‖ right(32)` from byte 0, so the left half is lanes 0–3
/// ([`crate::keccak::classes::NODE_ABSORBED`]).
const LEFT_BYTE: usize = 0;
/// The right half's start: lanes 4–7.
const RIGHT_BYTE: usize = LEFT_BYTE + DIGEST_BITS / 8;
/// `log₂` of the bits an `App.Preimages` hash exposes: its payload, the 128
/// bytes of its rate, bit `i` of byte `b` at `8b + i`.
pub const APP_BIT_LG: usize = 10;
/// Element slots an aligned rate block holds:
/// [`MESSAGE_RATE`] / [`ELEM_BYTES`].
const ELEM_SLOTS: usize = MESSAGE_RATE / ELEM_BYTES;
/// Bits of one absorbed element.
const ELEM_BITS: usize = 8 * ELEM_BYTES;

/// 128-bit slots a fresh-sponge block carries ([`MESSAGE_RATE`] /
/// [`ELEM_BYTES`]), the same sixteen lanes the transcript's
/// [`MESSAGE_RATE`] places (`docs/hash-function.md` §4.1).
const MESSAGE_SLOTS: usize = MESSAGE_RATE / ELEM_BYTES;

/// Which virtual table a region is a tile of
/// (`docs/recursion.md` §1.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    /// `Hashes = Y`, the permutation outputs.
    Hashes,
    /// `Preimages`, the permutation inputs' message view.
    Preimages,
}

/// **A tile's index** in its layout's list ([`HashLayout::spec`],
/// `docs/lowering.md` §3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct TileId(pub u32);

/// **A tile as data** (`docs/lowering.md` §3): a selected piece of one of
/// the two tables (`docs/recursion.md` §1.1) that a consumer reads as a
/// virtual column. Cells only the statement asserts (the capacity,
/// `region::fixed::Kind::Capacity`) are not tiles.
#[derive(Clone, Debug)]
pub struct TileSpec {
    /// The tile's name as the figure prints it.
    pub name: &'static str,
    /// Which of the two tables the tile is cut out of.
    pub side: Side,
    /// The [`crate::keccak::classes`] index the tile lives in.
    pub class: usize,
    /// Whether a claim on the tile leaves its bit coordinates free. Every
    /// other tile's claim is a packed-point evaluation, its seven low bit
    /// coordinates fixed at the packing point (`docs/selector-level.md` §2.1).
    pub bit_granular: bool,
    /// Where the child's transcript places the items the tile reads, for a
    /// tile of a transcript operand (T1, T2); none for a tile of a hash's
    /// own blocks.
    pub run: Option<Run>,
    /// Its shape, the child axis included, or why it has none here.
    tile: Result<Tile, String>,
}

/// **The tiles of the child's query set's operands** (`docs/lowering.md`
/// §4.2), each an index into [`HashLayout::spec`]; coordinates as the
/// module's table gives them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Reads {
    /// `Path.Hashes`: a node's digest, the first 32 rate bytes of a
    /// [`PATH_NODES`] output.
    pub node_digest: TileId,
    /// `Path.Children`: at level `d ∈ [1, path_levels)` the digest of node
    /// `(d − 1, q)`, lifted ([`HashLayout::lift`]); level 0's child is
    /// [`Reads::digest`] (`docs/global-circuit.md` §3).
    pub node_child: TileId,
    /// `Path.Preimages.left`: rate bytes `0..32` of a node's preimage.
    pub node_left: TileId,
    /// `Path.Preimages.right`: rate bytes `32..64`.
    pub node_right: TileId,
    /// `SC.Messages`: every element slot of every [`TRANSCRIPT`] block,
    /// over-covering (`docs/hash-layout.md` §3.2).
    pub duplex_msgs: TileId,
    /// `SC.Challenges`: digest lanes 0–3 of every [`TRANSCRIPT`] output.
    pub duplex_challenges: TileId,
    /// `SC.Accs`: lanes 0–3 of `Preimages` at each [`TRANSCRIPT`] block
    /// `j ≥ 1` that opens a call, the accumulator, over `(bit, block j)`
    /// (`docs/hash-layout.md` §7).
    pub duplex_accs: TileId,
    /// `SC.Digests`: lanes 0–3 of `Y` at block `j − 1` for each block `j` of
    /// [`Reads::duplex_accs`], over the same `(bit, block j)`, lifted one
    /// block ([`HashLayout::lift`]): the honest link is the two tiles equal.
    pub duplex_digests: TileId,
    /// `PCS.Cols`: the hash's payload, symbol `e` at 128-bit slot `e`.
    pub payload: TileId,
    /// `PCS.Caps`: the set's root as the transcript absorbs it.
    pub cap: TileId,
    /// `PCS.Row`: the set's message `ū` as the transcript absorbs it.
    pub u: TileId,
    /// `PCS.Sel`: the positions, the low `log₂ n` bits of each query
    /// challenge; bit-granular ([`TileSpec::bit_granular`]).
    pub positions: TileId,
    /// `Leaf.Hashes`: the hash's digest, lanes 0–3 of `Y` at its last block.
    pub digest: TileId,
    /// The group's application tiles, on a layout with an application class
    /// ([`HashLayout::with_application`], [`HashLayout::stacked`]).
    pub app: GroupApp,
}

impl Reads {
    /// These ids `by` tiles on: a group's in a stacked layout
    /// ([`HashLayout::stacked`]).
    fn shifted(self, by: u32) -> Self {
        let s = |t: TileId| TileId(t.0 + by);
        Self {
            node_digest: s(self.node_digest),
            node_child: s(self.node_child),
            node_left: s(self.node_left),
            node_right: s(self.node_right),
            duplex_msgs: s(self.duplex_msgs),
            duplex_challenges: s(self.duplex_challenges),
            duplex_accs: s(self.duplex_accs),
            duplex_digests: s(self.duplex_digests),
            payload: s(self.payload),
            cap: s(self.cap),
            u: s(self.u),
            positions: s(self.positions),
            digest: s(self.digest),
            app: match self.app {
                GroupApp::None => GroupApp::None,
                GroupApp::Host(a) => GroupApp::Host(AppReads { preimages: s(a.preimages), digests: s(a.digests), child_state: s(a.child_state) }),
                GroupApp::State(t) => GroupApp::State(s(t)),
            },
        }
    }
}

/// **A group's application tiles** (`docs/business-logic.md` §5.4,
/// G8): the application is group 0's, and every group of its level reads
/// its own children's `App.ChildState`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum GroupApp {
    /// No application on the level.
    #[default]
    None,
    /// Group 0's: the application's tiles, its own `App.ChildState` among them.
    Host(AppReads),
    /// A later group's own `App.ChildState`.
    State(TileId),
}

impl GroupApp {
    /// The application's tiles, on the group that holds them.
    pub fn host(self) -> Option<AppReads> {
        if let Self::Host(a) = self { Some(a) } else { None }
    }

    /// The group's `App.ChildState`, on a level with an application.
    pub fn child_state(self) -> Option<TileId> {
        match self {
            Self::None => None,
            Self::Host(a) => Some(a.child_state),
            Self::State(t) => Some(t),
        }
    }
}

/// **An application's tiles** (`docs/business-logic.md` §5.3), each an
/// index into [`HashLayout::spec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AppReads {
    /// `App.Preimages`: an application hash's payload, the 128 bytes of its
    /// rate, over `(bit, hash)`, `bit < 2^10`.
    pub preimages: TileId,
    /// `App.Digests`: lanes 0–3 of each [`APPLICATION`] output, over
    /// `(bit, hash)`.
    pub digests: TileId,
    /// `App.ChildState`, group 0's ([`GroupApp::State`] a later group's):
    /// each of the group's children's public state as its transcript
    /// absorbed it, the two slots after the key's in the opening, over
    /// `(bit)` and then the child (`docs/business-logic.md` §5.4, G8).
    pub child_state: TileId,
}

/// **A run of the child's transcript a tile reads** (`docs/lowering.md`
/// §4.2, rules T1 and T2): `items` items from slot 0 of [`TRANSCRIPT`]
/// block `first`, `per_block` to a block, none across one. Blocks are
/// instance offsets on the side the run is read from: sent elements on
/// `Preimages` (block `j`'s absorbed delta is instance `j`), squeezes on
/// `Hashes` (a challenge read from the image's state `b` is at block
/// `b − 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    /// The run's first block.
    pub first: usize,
    /// Its items.
    pub items: usize,
    /// The items a block holds.
    pub per_block: usize,
}

impl Run {
    /// **T1**: the elements `elems`, sent as items of `per` elements,
    /// `ELEM_SLOTS / per` items to a block.
    ///
    /// # Errors
    ///
    /// If an element is past `image` or not where the run puts it.
    pub fn sent(image: &Image, elems: &Range<usize>, per: usize) -> Result<Self, String> {
        Self::of(elems, per, ELEM_SLOTS / per, |e| element(image, e))
    }

    /// **T2**: the challenges `chals`, squeezed two a state from one state,
    /// challenge `k` at half `k mod 2`.
    ///
    /// # Errors
    ///
    /// If a challenge is past `image`, squeezed from the zero state, or not
    /// where the run puts it.
    pub fn squeezed(image: &Image, chals: &Range<usize>) -> Result<Self, String> {
        Self::of(chals, 1, 2, |c| challenge(image, c))
    }

    /// The blocks the run occupies.
    pub fn blocks(&self) -> Range<usize> {
        self.first..self.first + self.items.div_ceil(self.per_block)
    }

    /// The run of `atoms`, item `k` of `per` atoms at `at`'s block
    /// `first + k / per_block`, byte `ELEM_BYTES · (k mod per_block)`.
    fn of(atoms: &Range<usize>, per: usize, per_block: usize, at: impl Fn(usize) -> Result<(usize, usize), String>) -> Result<Self, String> {
        let first = at(atoms.start)?.0;
        let per_run = per * per_block;
        for (k, a) in atoms.clone().enumerate() {
            let (got, want) = (at(a)?, (first + k / per_run, ELEM_BYTES * (k % per_run)));
            if got != want {
                return Err(format!("atom {k} of the run lands at block {} byte {}, not block {} byte {}", got.0, got.1, want.0, want.1));
            }
        }
        Ok(Self { first, items: atoms.len() / per, per_block })
    }
}

/// Element `e`'s `(block, byte)` on `image`.
fn element(image: &Image, e: usize) -> Result<(usize, usize), String> {
    let s = image.element(e).ok_or_else(|| format!("element {e} is past the image"))?;
    Ok((s.block as usize, s.byte as usize))
}

/// Challenge `c`'s `(block, byte)` on `image`, its block on `Hashes`.
fn challenge(image: &Image, c: usize) -> Result<(usize, usize), String> {
    let s = image.challenge(c).ok_or_else(|| format!("challenge {c} is past the image"))?;
    let block = (s.block as usize).checked_sub(1).ok_or("a challenge squeezed from the zero state")?;
    Ok((block, s.byte as usize))
}

/// Zero claims grouped into one box: the same rate bits of a run of
/// consecutive [`TRANSCRIPT`] blocks on one side.
///
/// **The grouping is a layout choice**, stated here once: a claim joins the
/// box of its side and bits whose blocks it extends, else opens one; the
/// boxes are in the order their first claims are on the tape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZeroRun {
    /// `Preimages` for a read element's bits, `Hashes` for a challenge's.
    pub side: Side,
    /// The blocks.
    pub blocks: Range<usize>,
    /// The rate bits, inside one lane.
    pub bits: Range<usize>,
}

impl ZeroRun {
    /// **Z1**: the zero claims `zeros` placed on `image` and boxed.
    ///
    /// # Errors
    ///
    /// If an atom is past `image`, or a claim crosses a lane.
    fn boxes(image: &Image, zeros: &[ZeroBits]) -> Result<Vec<Self>, String> {
        let mut out: Vec<Self> = Vec::new();
        for z in zeros {
            let (side, (block, byte)) = match z.of {
                BitsOf::Msg => (Side::Preimages, element(image, z.atom)?),
                BitsOf::Challenge => (Side::Hashes, challenge(image, z.atom)?),
            };
            let bits = 8 * byte + z.bits.start..8 * byte + z.bits.end;
            if bits.start / 64 != (bits.end - 1) / 64 {
                return Err(format!("a zero claim on rate bits {bits:?}, across a lane"));
            }
            match out.iter_mut().find(|r| r.side == side && r.bits == bits && r.blocks.end == block) {
                Some(r) => r.blocks.end += 1,
                None => out.push(Self { side, blocks: block..block + 1, bits }),
            }
        }
        Ok(out)
    }
}

/// Where the hash tables' tiles are: the instance axis, the path
/// dimensions and the transcript's length. The flat index of both tables
/// is `cell + 4096 · instance`, [`bits`] wide.
///
/// [`bits`]: HashLayout::bits
#[derive(Clone)]
pub struct HashLayout {
    /// The instance axis: class regions, their bases and their widths, group
    /// by group.
    pub lay: Layout,
    /// `ν + 12`, the flat index of `X` / `Y` / `Preimages`.
    pub bits: usize,
    /// What each group's walk read, in group order ([`Self::stacked`],
    /// `docs/lowering.md` §5.1): one for one artifact's children.
    pub groups: Vec<Walk>,
    /// The tiles, every group's, in group order and each group's in figure
    /// order ([`Self::spec`]).
    tiles: Vec<TileSpec>,
    /// Each tile's pieces split at the block boundary
    /// ([`super::select`]'s halves), made once with the tiles, so every
    /// selector run reads the same accessors and their walks' tables.
    halves: Vec<Result<Vec<Halves>, String>>,
    /// The successor pairs' expanded nodes ([`super::shift::successor_pairs`]),
    /// made once with the classes.
    successor: Vec<morps_core::expanded::Node>,
    /// The fixed-bytes claims' specs ([`super::fixed::try_specs`]), made once
    /// with the tiles.
    fixed: Result<Vec<super::fixed::FixedClaimSpec>, String>,
}

/// **What one group's walk read** (`docs/lowering.md` §5.1): its children's
/// query set, its transcript's image facts, its arity and its tiles' ids.
#[derive(Clone)]
pub struct Walk {
    /// The child's query set the layout is walked from ([`HashLayout::of_query`]).
    pub query: QuerySet,
    /// Real transcript permutations — the [`TRANSCRIPT`] class's blocks.
    pub transcript_blocks: usize,
    /// The transcript's schedule-fixed bytes, which [`super::fixed`]'s framing
    /// and label claims pin (`docs/selector-level.md` §2).
    pub framing: super::fixed::Framing,
    /// The query set's zero claims, placed and boxed ([`ZeroRun`]): not
    /// tiles; the statement checks them (`crate::keccak::region::fixed`).
    pub zeros: Vec<ZeroRun>,
    /// The children whose openings the workload holds side by side, `K`
    /// (`docs/recursion.md` §10.1), all of one shape: every class
    /// `K` times over. [`Self::query`], [`Self::zeros`], [`Self::framing`],
    /// [`TileSpec::run`] and [`Self::transcript_blocks`] describe one child.
    pub arity: usize,
    /// Which tile is which operand's.
    pub reads: Reads,
}

impl Walk {
    /// The child axis's width: `⌈log₂ K⌉` coordinates over the
    /// [`Self::arity`] children.
    pub fn lg_k(&self) -> usize {
        morps_core::mle::log2_ceil(self.arity)
    }

    /// The path's dimensions, read off the query set's cap and positions
    /// (`docs/lowering.md` §4.2, T5).
    pub fn dims(&self) -> MerkleDims {
        let q = &self.query;
        MerkleDims::new(log2_ceil(q.root.len() / CapMsg::ARITY), q.path_levels(), q.queries.len())
    }
}

/// A piece split at the block boundary ([`super::select::halves`]).
#[derive(Clone)]
pub(super) struct Halves {
    /// The in-block half.
    pub low: Accessor,
    /// The instance half.
    pub high: Accessor,
    /// On a lifted tile, the local side's instance half with the pair's
    /// expanded node.
    pub local: Option<(Accessor, morps_core::expanded::Node)>,
}

impl HashLayout {
    /// **The layout of `arity` children of one shape** side by side
    /// (`docs/recursion.md` §10.1), read off one child's tape: its one query
    /// set and its Fiat–Shamir duplex
    /// from its schedule (its level's tape runs through its opening,
    /// `docs/recursion.md` §11), keyed as the child's transcript was
    /// (`morps_core::transcript::Transcript::keyed`). [`Self::of_query`]
    /// places it.
    ///
    /// # Errors
    ///
    /// A tape of other than one query set, and as [`Self::of_query`].
    pub fn of(tape: &Tape, keyed: Keyed<'_>, arity: usize) -> Result<Self, String> {
        Self::of_placed(tape, &absorb::place(tape.transcript().map(|(_, e)| e), keyed), arity)
    }

    /// [`Self::of`] over `image`, the tape's transcript already placed
    /// (`morps_core::absorb::place` under the child's key): a setup places
    /// it once for this and the child's plan.
    ///
    /// # Errors
    ///
    /// As [`Self::of`].
    pub fn of_placed(tape: &Tape, image: &Image, arity: usize) -> Result<Self, String> {
        let [q] = &tape.query_sets[..] else { return Err(format!("a child of {} query sets, and an opening is one", tape.query_sets.len())) };
        Self::of_image(q, tape.transcript().map(|(_, e)| e), image, arity)
    }

    /// **The hash walk** (`docs/lowering.md` §4): the layout of `arity`
    /// children whose query set is `q` and whose schedule is `steps`: the transcript placed once
    /// (`morps_core::absorb::place`), the block count, the [`Framing`]
    /// and the zero boxes read off that image, the classes `arity` times
    /// over ([`crate::keccak::classes::of`]) and the tiles of the set's
    /// operands ([`Reads`]). A recorded child's `q` is its tape's
    /// ([`Self::of`]); a fixture writes one by hand.
    ///
    /// [`Framing`]: super::fixed::Framing
    ///
    /// # Errors
    ///
    /// For an arity of zero, nonces the schedule does not place
    /// ([`QuerySet::zeros`]), if the image does not open with a label and a verifier key
    /// ([`super::fixed::Framing::of`]) or does not place an operand's items
    /// as its tile reads them ([`Run`], [`ZeroRun`]).
    pub fn of_query(q: &QuerySet, steps: impl Iterator<Item = Event> + Clone, keyed: Keyed<'_>, arity: usize) -> Result<Self, String> {
        Self::of_image(q, steps.clone(), &absorb::place(steps, keyed), arity)
    }

    /// [`Self::of_query`] over `image`, `steps` placed.
    fn of_image(q: &QuerySet, steps: impl Iterator<Item = Event> + Clone, image: &Image, arity: usize) -> Result<Self, String> {
        if arity == 0 {
            return Err("a layout of no child".to_string());
        }
        let zeros = q.zeros(&morps_core::query::before(steps))?;
        let framing = super::fixed::Framing::of(image)?;
        let transcript_blocks = image.perms();
        let lay = crate::keccak::sponge::layout(&crate::keccak::classes::of(q, transcript_blocks)).copies(arity).with_calls(TRANSCRIPT, &image.blocks());
        let bits = lay.nu + STATE_VARS;
        let walk = Walk { query: q.clone(), transcript_blocks, framing, zeros: ZeroRun::boxes(image, &zeros)?, arity, reads: Reads::default() };
        let mut h = Self { lay, bits, groups: vec![walk], tiles: Vec::new(), halves: Vec::new(), successor: Vec::new(), fixed: Ok(Vec::new()) };
        (h.tiles, h.groups[0].reads) = h.read_tiles(image)?;
        h.tiles_read_no_pad()?;
        Ok(h.with_halves())
    }

    /// **Groups on one instance axis** (`docs/lowering.md` §5.2, G1, G2):
    /// each layout's window whole, in the order given, at the next multiple
    /// of its own size ([`Layout::stacked`]); its tiles, classes and tile ids
    /// moved with it and its walk kept; a stack of one layout is that
    /// layout, as a stack of one matrix is the matrix.
    ///
    /// # Errors
    ///
    /// An application is the first layout's ([`Self::with_application`]
    /// before the stack, `docs/business-logic.md` §5.4, G8): each later
    /// layout then adds its own `App.ChildState` tile, its
    /// [`GroupApp::State`].
    ///
    /// # Errors
    ///
    /// If no layout is given, a layout but the first holds an application, a
    /// later layout's public item has no state, or a tile reads a pad or
    /// another group's instance.
    pub fn stacked(mut parts: Vec<HashLayout>) -> Result<Self, String> {
        if parts.len() == 1 {
            return Ok(parts.swap_remove(0));
        }
        if parts.is_empty() {
            return Err("a stack of no layout".into());
        }
        if parts[1..].iter().any(|p| p.app_hashes() > 0) {
            return Err("an application on a group other than the first (docs/business-logic.md §5.4)".into());
        }
        let app = parts[0].groups[0].reads.app.host().is_some();
        let lay = Layout::stacked(parts.iter().map(|p| p.lay.clone()).collect());
        let (mut tiles, mut groups) = (Vec::new(), Vec::<Walk>::new());
        for (mut part, a) in morps_field::ZipEq::zip_eq(parts.into_iter(), &lay.groups) {
            let first = tiles.len() as u32;
            if app && !groups.is_empty() {
                let state = part.child_state_spec()?;
                part.tiles.push(state);
                part.groups[0].reads.app = GroupApp::State(TileId(part.tiles.len() as u32 - 1));
            }
            tiles.extend(part.tiles.into_iter().map(|mut t| {
                t.class += a.first;
                if let Ok(tile) = &mut t.tile {
                    tile.base += a.base * BLOCK_CELLS;
                }
                t
            }));
            groups.extend(part.groups.into_iter().map(|w| Walk { reads: w.reads.shifted(first), ..w }));
        }
        let h = Self { bits: lay.nu + STATE_VARS, lay, groups, tiles, halves: Vec::new(), successor: Vec::new(), fixed: Ok(Vec::new()) };
        h.tiles_read_no_pad()?;
        Ok(h.with_halves())
    }

    /// The tiles in figure order, one a [`Reads`] field, each with the child
    /// axis ([`Self::child_axis`]); `Path.Children` has none on a path of
    /// one level. A transcript operand's tile is its run on `image`
    /// ([`TileSpec::run`]).
    fn read_tiles(&self, image: &Image) -> Result<(Vec<TileSpec>, Reads), String> {
        use Side::{Hashes, Preimages};
        let q = &self.one().query;
        let span = |r: &Range<u32>| r.start as usize..r.end as usize;
        let cap = Run::sent(image, &span(&q.root), CapMsg::ARITY).map_err(|e| format!("PCS.Caps: {e}"))?;
        let u = Run::sent(image, &span(q.message()), 1).map_err(|e| format!("PCS.Row: {e}"))?;
        if !u.items.is_multiple_of(ELEM_SLOTS) {
            return Err(format!("PCS.Row: {} elements do not fill their last block: a pad nothing constrains", u.items));
        }
        let positions = Run::squeezed(image, &span(&q.queries)).map_err(|e| format!("PCS.Sel: {e}"))?;
        let mut tiles = Vec::new();
        let mut add = |name, side, class, bit_granular, run, tile: Result<Tile, String>| {
            let tile = tile.map(|mut t| {
                let child = self.child_axis();
                t.parts.iter_mut().for_each(|p| p.higher.extend(child.iter().cloned()));
                t
            });
            tiles.push(TileSpec { name, side, class, bit_granular, run, tile });
            TileId(tiles.len() as u32 - 1)
        };
        // `(bit: 7, element: 3)` packs as `128·element + bit`, which is the
        // rate bit index itself, so `SC.Messages`' two axes are one ten-bit
        // axis for cutting.
        let duplex = |n| Tile::rate_bits(0, n, vec![self.transcript_block_field()], self.lay.classes[TRANSCRIPT].base * BLOCK_CELLS);
        let accs = self.accumulators(image);
        let reads = Reads {
            node_digest: add("Path.Hashes", Hashes, PATH_NODES, false, None, Ok(self.path(0)?)),
            node_child: add("Path.Children", Hashes, PATH_NODES, false, None, self.path_children()),
            node_left: add("Path.Preimages.left", Preimages, PATH_NODES, false, None, Ok(self.path(LEFT_BYTE)?)),
            node_right: add("Path.Preimages.right", Preimages, PATH_NODES, false, None, Ok(self.path(RIGHT_BYTE)?)),
            duplex_msgs: add("SC.Messages", Preimages, TRANSCRIPT, false, None, Ok(duplex(ELEM_SLOTS * ELEM_BITS))),
            duplex_challenges: add("SC.Challenges", Hashes, TRANSCRIPT, false, None, Ok(duplex(DIGEST_BITS))),
            duplex_accs: add("SC.Accs", Preimages, TRANSCRIPT, false, None, accs.clone()),
            duplex_digests: add("SC.Digests", Hashes, TRANSCRIPT, false, None, previous_digests(accs)),
            payload: add("PCS.Cols", Preimages, LEAVES, false, None, Ok(self.pcs_cols()?)),
            cap: add("PCS.Caps", Preimages, TRANSCRIPT, false, Some(cap), Ok(self.sent(cap, DIGEST_BITS)?)),
            u: add("PCS.Row", Preimages, TRANSCRIPT, false, Some(u), Ok(self.sent(u, ELEM_BITS)?)),
            positions: add("PCS.Sel", Hashes, TRANSCRIPT, true, Some(positions), Ok(self.squeezed(positions, q.log_domain as usize)?)),
            digest: add("Leaf.Hashes", Hashes, LEAVES, false, None, Ok(self.leaf_hashes()?)),
            app: GroupApp::None,
        };
        Ok((tiles, reads))
    }

    /// **This layout with an application** (`docs/business-logic.md` §5):
    /// one more class of `hashes` one-block hashes under
    /// [`morps_hash::domain::APPLICATION`], [`APPLICATION`] in the class
    /// order, placed in the first aligned gap of the instance axis
    /// ([`crate::keccak::sponge::layout`]), and its three tiles
    /// ([`AppReads`]). The classes before it keep their places, so every
    /// other tile is unchanged.
    ///
    /// # Errors
    ///
    /// If `hashes` is not a power of two, since a `Hashes`-side box must hold
    /// real instances only, the layout is a stack or already has an
    /// application, the class lengthens one child's axis at arity above one
    /// (every child's copy would move), or a tile of the new layout reads a
    /// pad (`Self::tiles_read_no_pad`). At arity one a class past every gap
    /// lengthens the axis: no class moves and there is no child axis.
    pub fn with_application(mut self, hashes: usize) -> Result<Self, String> {
        use crate::keccak::sponge::{HashClass, Salt};
        if !hashes.is_power_of_two() {
            return Err(format!("an application class of {hashes} hashes, not a power of two"));
        }
        if self.lay.groups.len() != 1 {
            return Err("an application on a stacked layout: it is group 0's, added before the stack (docs/business-logic.md §5.4)".into());
        }
        if self.lay.groups[0].one != APPLICATION {
            return Err("the layout already holds an application class".into());
        }
        let mut classes: Vec<HashClass> =
            self.lay.classes[..APPLICATION].iter().map(|r| HashClass { hashes: r.real, payload_len: r.payload_len, tag: r.tag, salt: r.salt }).collect();
        classes.push(HashClass { hashes, payload_len: APP_PAYLOAD, tag: morps_hash::domain::APPLICATION, salt: Salt::Unsalted });
        // The classes before it keep their shift too: the transcript's is
        // its calls' ([`Layout::with_calls`]).
        let lay = crate::keccak::sponge::layout(&classes).copies(self.one().arity).with_calls(TRANSCRIPT, &self.lay.classes[TRANSCRIPT].calls.clone());
        // Every other tile holds the child's stride, one child's axis.
        if self.one().arity > 1 && lay.groups[0].lg_copy != self.lay.groups[0].lg_copy {
            return Err(format!("an application class of {hashes} hashes fits no gap of a child's axis"));
        }
        debug_assert!(
            morps_field::ZipEq::zip_eq(lay.classes[..APPLICATION].iter(), &self.lay.classes[..APPLICATION]).all(|(a, b)| a.base == b.base),
            "a class moved"
        );
        self.lay = lay;
        self.bits = self.lay.nu + STATE_VARS;
        let c = &self.lay.classes[APPLICATION];
        let hash = Field::new(c.lg_h, c.real, BLOCK_CELLS);
        let base = c.base * BLOCK_CELLS;
        let state = self.child_state_spec()?;
        let mut add = |name, side, class, tile: Tile| {
            self.tiles.push(TileSpec { name, side, class, bit_granular: false, run: None, tile: Ok(tile) });
            TileId(self.tiles.len() as u32 - 1)
        };
        let preimages = add("App.Preimages", Side::Preimages, APPLICATION, Tile::rate_bits(0, 1 << APP_BIT_LG, vec![hash.clone()], base));
        let digests = add("App.Digests", Side::Hashes, APPLICATION, Tile::rate_bits(0, DIGEST_BITS, vec![hash], base));
        self.tiles.push(state);
        let app = AppReads { preimages, digests, child_state: TileId(self.tiles.len() as u32 - 1) };
        self.groups[0].reads.app = GroupApp::Host(app);
        self.tiles_read_no_pad()?;
        Ok(self.with_halves())
    }

    /// **`App.ChildState`** of this one group's children: [`Self::child_state`]
    /// over the child axis, read off the walk's framing alone.
    fn child_state_spec(&self) -> Result<TileSpec, String> {
        let mut state = self.child_state()?;
        state.parts[0].higher.extend(self.child_axis());
        Ok(TileSpec { name: "App.ChildState", side: Side::Preimages, class: TRANSCRIPT, bit_granular: false, run: None, tile: Ok(state) })
    }

    /// The opening's public state, the public item's last two slots, after
    /// the key's and the parameters' ([`super::fixed::Framing::start`],
    /// `docs/network-parameters.md` §2.2), as one 256-bit tile of the
    /// [`TRANSCRIPT`] block holding them.
    fn child_state(&self) -> Result<Tile, String> {
        let f = &self.one().framing;
        let slot = (f.start + f.public).saturating_sub(morps_core::channel::STATE_ELEMS);
        if f.public < morps_core::channel::public_elems(0) || slot % ELEM_SLOTS + 2 > ELEM_SLOTS {
            return Err(format!("App.ChildState: a public item of {} slots from slot {}, not a key and a state in one block", f.public, f.start));
        }
        let t = &self.lay.classes[TRANSCRIPT];
        let base = (t.base + (slot / ELEM_SLOTS) * t.hashes) * BLOCK_CELLS;
        Ok(Tile::rate_bits(ELEM_BYTES * (slot % ELEM_SLOTS), DIGEST_BITS, Vec::new(), base))
    }

    /// The application's hashes, zero without one.
    pub fn app_hashes(&self) -> usize {
        self.lay.groups.iter().flat_map(|a| &self.lay.classes[a.first..a.first + a.one]).find(|c| !c.per_child()).map_or(0, |c| c.real)
    }

    /// Group `g`'s children, by slot: the children are listed group by
    /// group, each group's in its child order (`docs/lowering.md` §5.1).
    pub fn slots(&self, g: usize) -> Range<usize> {
        let first = self.groups[..g].iter().map(|w| w.arity).sum();
        first..first + self.groups[g].arity
    }

    /// The one group's walk of a layout under construction: a layout is
    /// built from one walk ([`Self::of_query`]) and only then stacked
    /// ([`Self::stacked`]).
    ///
    /// # Panics
    ///
    /// If the layout holds two groups.
    fn one(&self) -> &Walk {
        let [w] = &self.groups[..] else { panic!("a layout of {} groups is built from one walk", self.groups.len()) };
        w
    }

    /// Every tile, in figure order.
    pub fn ids(&self) -> impl Iterator<Item = TileId> {
        (0..self.tiles.len() as u32).map(TileId)
    }

    /// The tile `id` names.
    pub fn spec(&self, id: TileId) -> &TileSpec {
        &self.tiles[id.0 as usize]
    }

    /// **No tile reads a pad instance**, on either side: every cell of
    /// every expressible tile sits at a real block of a real hash of its own
    /// group's. A pad's
    /// input is zero by the commitment's form and no fixed-bytes claim
    /// covers it (`docs/hash-layout.md` §6), so a tile reading one would
    /// read a value nothing pins. Checked per part and higher coordinate:
    /// a part's cut window stays inside one instance.
    fn tiles_read_no_pad(&self) -> Result<(), String> {
        let real = |inst: usize, regions: &Range<usize>| {
            self.lay.classes[regions.clone()].iter().any(|c| {
                let local = inst.wrapping_sub(c.base);
                inst >= c.base && local < c.hashes * c.blocks.next_power_of_two() && local % c.hashes < c.real && local / c.hashes < c.blocks
            })
        };
        for (spec, t) in self.tiles.iter().filter_map(|s| Some((s, s.tile.as_ref().ok()?))) {
            // A tile reads its own group's instances alone (`docs/lowering.md` §5.2, G2).
            let regions = self.lay.groups[self.lay.group_of(spec.class)].regions(&self.lay.classes);
            for part in t.parts.iter().filter(|p| p.lo < p.hi) {
                let total: usize = part.higher.iter().map(Field::count).product();
                for i in 0..total {
                    let (mut rest, mut flat) = (i, t.base);
                    for f in &part.higher {
                        flat += f.stride * (f.lo + rest % f.count());
                        rest /= f.count();
                    }
                    let inst = (flat + t.cut_cell[part.lo]) >> STATE_VARS;
                    if !real(inst, &regions) {
                        return Err(format!("{}: the tile reads instance {inst}, a pad or another group's", spec.name));
                    }
                }
            }
        }
        Ok(())
    }

    /// Whether the tile has an accessor decomposition on this layout: every
    /// tile but `Path.Children` on a path of one level.
    /// [`HashLayout::local_bits`], [`HashLayout::cells`] and
    /// [`HashLayout::pieces`] refuse exactly these, saying why.
    pub fn expressible(&self, id: TileId) -> bool {
        self.spec(id).tile.is_ok()
    }

    /// The region's cells in local order, computed from the byte layout: the
    /// specification. Entry `i` is the flat cell of the local coordinate packed
    /// at `i` (field 0 low, as [`Accessor::cells`] packs it, plus the tile's
    /// [`HashLayout::lift`]); `usize::MAX` marks a padded coordinate outside
    /// the region. `2^local_bits` long.
    pub fn cells(&self, id: TileId) -> Result<Vec<usize>, String> {
        let t = self.tile(id)?;
        let mut out = vec![usize::MAX; 1usize << t.local_bits()];
        for part in &t.parts {
            let total: usize = part.higher.iter().map(Field::count).product();
            for i in 0..total {
                let (mut rest, mut packed, mut flat, mut shift) = (i, 0usize, t.base, t.cut_lg);
                for f in &part.higher {
                    let x = f.lo + rest % f.count();
                    rest /= f.count();
                    packed |= x << shift;
                    shift += f.lg;
                    flat += f.stride * x;
                }
                for c in part.lo..part.hi {
                    out[(packed | c) + t.lift] = flat + t.cut_cell[c];
                }
            }
        }
        Ok(out)
    }

    /// The region as a sum of accessors over one local coordinate space: for
    /// each of the tile's parts, one piece per affine stretch of the cut axis
    /// inside the part's window, with the part's higher ranges. Every piece's
    /// offset is the class's base plus an in-block delta, so every piece
    /// factors at the block boundary ([`super::select`]'s demand). The cuts are
    /// read off the in-block cell map alone, so this costs nothing per
    /// instance.
    pub fn pieces(&self, id: TileId) -> Result<Vec<Accessor>, String> {
        let t = self.tile(id)?;
        let mut out: Vec<Accessor> = Vec::new();
        for part in &t.parts {
            let mut lo = part.lo;
            while lo < part.hi {
                let delta = t.cut_cell[lo] as isize - lo as isize;
                let mut hi = lo + 1;
                while hi < part.hi && t.cut_cell[hi] as isize - hi as isize == delta {
                    hi += 1;
                }
                let offset = usize::try_from(t.base as isize + delta).map_err(|_| format!("{}: a piece starts below cell zero", self.spec(id).name))?;
                let mut fields = vec![Field::range(t.cut_lg, lo, hi, 1)];
                fields.extend(part.higher.iter().cloned());
                out.push(Accessor::new(self.bits, offset, fields)?);
                lo = hi;
            }
        }
        Ok(out)
    }

    /// **Its tables at their lengths**, each remade at its length one at a
    /// time: for a holder that keeps the layout for a setup's life rather
    /// than a copy of it.
    pub fn shrink_to_fit(&mut self) {
        self.lay = self.lay.clone();
        self.groups = self.groups.clone();
        self.tiles = self.tiles.clone();
        self.halves = self.halves.clone();
        self.successor = self.successor.clone();
        self.fixed = self.fixed.clone();
    }

    /// The layout with its tiles' halves and its successor nodes made.
    fn with_halves(mut self) -> Self {
        self.halves = (0..self.tiles.len() as u32)
            .map(|i| {
                let lift = self.lift(TileId(i))?;
                self.pieces(TileId(i))?
                    .iter()
                    .map(|p| {
                        let (low, high, local) = super::select::halves(p, lift)?;
                        let local = local.map(|l| {
                            let node = morps_core::expanded::Node::new(morps_cart::affine::Affine::Pair((*l).clone(), (*high).clone()));
                            (l, node)
                        });
                        Ok(Halves { low, high, local })
                    })
                    .collect()
            })
            .collect();
        self.successor = super::shift::successor_pairs(&self)
            .into_iter()
            .map(|(s, d)| morps_core::expanded::Node::new(morps_cart::affine::Affine::Pair((*s).clone(), (*d).clone())))
            .collect();
        self.fixed = super::fixed::build_specs(&self);
        self
    }

    /// The fixed-bytes claims' specs, made with the layout.
    pub(super) fn fixed_specs(&self) -> &Result<Vec<super::fixed::FixedClaimSpec>, String> {
        &self.fixed
    }

    /// A tile's pieces split at the block boundary, made with the layout.
    ///
    /// # Errors
    ///
    /// As [`Self::pieces`], or a piece that does not factor there.
    pub(super) fn halves(&self, id: TileId) -> Result<&[Halves], String> {
        self.halves.get(id.0 as usize).ok_or_else(|| format!("tile {} is not this layout's", id.0))?.as_deref().map_err(Clone::clone)
    }

    /// The successor pairs' expanded nodes, made with the layout.
    pub(super) fn successor_nodes(&self) -> &[morps_core::expanded::Node] {
        &self.successor
    }

    /// How far the tile's local index sits above its pieces' own: zero for
    /// every tile but `Path.Children` ([`Reads::node_child`]), whose local level is one more
    /// than the node level its piece reads (`2^8`, one level of the packing),
    /// and `SC.Digests` ([`Reads::duplex_digests`]), whose local block is one
    /// more than the block its piece reads (`2^8` likewise).
    /// A lifted tile's weight is the pair [`local_side`] and the piece make
    /// (`piece_eval`, `piece_table`); a selector run carries its instance
    /// half as that pair (`super::select::InstanceFactor::Lifted`).
    ///
    /// # Errors
    ///
    /// As [`HashLayout::local_bits`].
    pub fn lift(&self, id: TileId) -> Result<usize, String> {
        self.tile(id).map(|t| t.lift)
    }

    /// The coordinates a consumer's point carries for this region.
    ///
    /// # Errors
    ///
    /// A tile with no accessor decomposition on this layout
    /// ([`HashLayout::expressible`]), saying why.
    pub fn local_bits(&self, id: TileId) -> Result<usize, String> {
        self.tile(id).map(|t| t.local_bits())
    }

    /// A tile's shape: the cut axis, the cell each of its values lands in,
    /// and the whole axes above it, the child axis ([`Self::child_axis`]) last.
    fn tile(&self, id: TileId) -> Result<&Tile, String> {
        self.spec(id).tile.as_ref().map_err(Clone::clone)
    }

    /// The child axis of a tile: `⌈log₂ K⌉` coordinates at the top of the
    /// local index, child `c` at `c` times one child's axis
    /// ([`crate::keccak::sponge::Layout::copies`]; `docs/lowering.md` §4.2,
    /// T7). None at `K = 1`.
    fn child_axis(&self) -> Vec<Field> {
        let (lg, w) = (self.one().lg_k(), self.one());
        if lg == 0 {
            return Vec::new();
        }
        vec![Field::new(lg, w.arity, BLOCK_CELLS << self.lay.groups[0].lg_copy)]
    }

    /// The child axis over the instances of class `class`, for a box on the
    /// instance index: none for a class that is no child's
    /// ([`crate::keccak::sponge::ClassRegion::per_child`]) or at `K = 1`.
    pub(super) fn child_instances(&self, class: usize) -> Option<Field> {
        let g = self.lay.group_of(class);
        let (w, a) = (&self.groups[g], &self.lay.groups[g]);
        (w.lg_k() > 0 && self.lay.classes[class].per_child()).then(|| Field::new(w.lg_k(), w.arity, 1 << a.lg_copy))
    }

    /// The leaves' digests: lanes 0–3 of `Y` at each leaf's last block, over
    /// `(bit, query)`; the window starts at `base + (blocks − 1)·hashes` and
    /// the query axis steps one instance.
    fn leaf_hashes(&self) -> Result<Tile, String> {
        let c = &self.lay.classes[LEAVES];
        let (queries, lg_q) = (self.one().dims().queries as usize, self.one().dims().log_queries as usize);
        if queries == 0 {
            return Err("Leaf.Hashes: an opening with no queries has no leaves".to_string());
        }
        Ok(Tile::rate_bits(0, DIGEST_BITS, vec![Field::new(lg_q, queries, BLOCK_CELLS)], (c.base + (c.blocks - 1) * c.hashes) * BLOCK_CELLS))
    }

    /// The opened columns: one leaf per query, symbol `e` at the 128-bit slot
    /// `e` of the leaf's payload (block `e ≫ 3`, in-block lanes `2(e ∧ 7)`
    /// and `2(e ∧ 7) + 1`). The symbol count is read off the class's
    /// `payload_len`. A hiding leaf's salt rides lane 16, so it does not move
    /// the tile; a salted leaf's blocks past its payload are
    /// `super::fixed`'s to pin.
    fn pcs_cols(&self) -> Result<Tile, String> {
        let queries = self.leaf_queries("PCS.Cols")?;
        let n = self.lay.classes[LEAVES].payload_len / ELEM_BYTES;
        self.item_tile(LEAVES, 0, 0..n, log2_ceil(n), ELEM_BITS, queries)
    }

    /// The query axis a leaf tile carries: one leaf an instance of the
    /// [`LEAVES`] class.
    fn leaf_queries(&self, name: &str) -> Result<Vec<Field>, String> {
        let (queries, lg_q) = (self.one().dims().queries as usize, self.one().dims().log_queries as usize);
        if queries == 0 {
            return Err(format!("{name}: an opening with no queries has no leaves"));
        }
        Ok(vec![Field::new(lg_q, queries, BLOCK_CELLS)])
    }

    /// **T1's tile**: a sent run's items of `item_bits` bits over
    /// `(bit, item)` ([`Self::item_tile`]).
    fn sent(&self, run: Run, item_bits: usize) -> Result<Tile, String> {
        self.item_tile(TRANSCRIPT, run.first, 0..run.items, log2_ceil(run.items), item_bits, vec![])
    }

    /// **T2's tile**: bits `0..len` of each squeeze's low lane in a run,
    /// over `(bit, squeeze)`.
    ///
    /// Squeeze `k` sits at rate bytes `16·(k mod 2)` onward of `Y` at block
    /// `first + k/2`, so the squeeze index's low bit joins the bit axis as
    /// the cut axis (`(k mod 2)·2^{lg_bit} + bit`) and the rest is the block,
    /// one instance of stride. The bit axis is the consuming engine's width
    /// (`QueryDims::period_lg`, `docs/lowering.md` §4.2 T2): over several
    /// children it holds the child's bits above the run's, zeros the tile
    /// leaves to the engine. With `len` not a power of two the cut axis
    /// holds two windows, one part each; an odd count leaves the last
    /// block's high half out. Every bit is in lane 0 or 2 (`len ≤ 64`).
    fn squeezed(&self, run: Run, len: usize) -> Result<Tile, String> {
        let n = run.items;
        if n == 0 || len == 0 || len > 64 {
            return Err(format!("{n} squeezes of {len} bits is no tile"));
        }
        let c = &self.lay.classes[TRANSCRIPT];
        let lg_bit = crate::lookup_encode::query::QueryDims::period_lg(len, self.one().lg_k());
        let lg_q = morps_core::mle::log2_ceil(n);
        let halves = if lg_q == 0 { 1 } else { 2 };
        let cut_lg = lg_bit + usize::from(lg_q > 0);
        let mut cut_cell = vec![0usize; 1usize << cut_lg];
        for h in 0..halves {
            for b in 0..len {
                cut_cell[(h << lg_bit) | b] = rate_bit_cell(ELEM_BYTES * h + b / 8, b % 8);
            }
        }
        let lg_blk = lg_q.saturating_sub(1);
        let mut parts = Vec::with_capacity(halves);
        for (h, blk) in [n.div_ceil(2), n / 2].into_iter().enumerate().take(halves).filter(|&(_, b)| b > 0) {
            let higher = if lg_blk > 0 { vec![Field::new(lg_blk, blk, BLOCK_CELLS << c.lg_h)] } else { vec![] };
            parts.push(Part { lo: h << lg_bit, hi: (h << lg_bit) + len, higher });
        }
        Ok(Tile { cut_lg, cut_cell, parts, base: (c.base + (run.first << c.lg_h)) * BLOCK_CELLS, lift: 0 })
    }

    /// A run of items of `item_bits` bits (a power of two from 8 to a
    /// block's 1,024 payload bits), item `k` at payload bit `item_bits·k`
    /// counted from slot 0 of block `first` of `class`'s payload (`0` for a
    /// hash's own payload), over the local axes `(bit, item)` with `extra`
    /// above them. The item axis is `axis_lg` bits wide and the tile holds
    /// the items `items`, every other item index padded; the local item index
    /// is the run's own, so the tile's first item need not be the run's.
    ///
    /// The item axis's low `lg(items per block)` bits (fewer when the axis
    /// is narrower) join the bit axis as the cut axis; the rest is the block
    /// index. The in-block offset is `item_bits·(k mod per_block)` and
    /// nothing wraps, so the cut map is one map for the whole tile; a range
    /// that does not start or end on a block adds a part for each partial
    /// block.
    fn item_tile(&self, class: usize, first: usize, items: Range<usize>, axis_lg: usize, item_bits: usize, extra: Vec<Field>) -> Result<Tile, String> {
        let c = &self.lay.classes[class];
        let block_bits = MESSAGE_SLOTS * ELEM_BITS;
        assert!(item_bits.is_power_of_two() && (8..=block_bits).contains(&item_bits), "an item is a power-of-two run of bytes inside one block");
        if items.is_empty() {
            return Err(format!("class {class}: a run of 0 items is empty"));
        }
        if items.end > 1usize << axis_lg {
            return Err(format!("class {class}: item {} is past a {axis_lg}-bit item axis", items.end - 1));
        }
        let per_block = block_bits / item_bits;
        let lo_bits = axis_lg.min(per_block.trailing_zeros() as usize);
        let lg_hi = axis_lg - lo_bits;
        let per_lo = 1usize << lo_bits;
        let item_lg = item_bits.trailing_zeros() as usize;
        let cut_lg = item_lg + lo_bits;

        // The cut axis packs `(bit, item mod per_lo)` as
        // `item_bits·i_lo + bit`, which is the in-block bit offset itself:
        // `item_bits·i_lo < block_bits` always, so the run stays inside the
        // block it started in.
        let mut cut_cell = vec![0usize; 1usize << cut_lg];
        for (at, cell) in cut_cell.iter_mut().enumerate() {
            *cell = rate_bit_cell(at / 8, at % 8);
        }

        // `(item window, block range)` per part: a partial first block, the
        // whole blocks, a partial last block.
        let mask = per_lo - 1;
        let (b0, b1) = (items.start >> lo_bits, (items.end - 1) >> lo_bits);
        let (s, e) = (items.start & mask, ((items.end - 1) & mask) + 1);
        let windows = if b0 == b1 {
            vec![(s, e, b0, b0 + 1)]
        } else {
            // A window that is a whole block joins the middle run.
            let (head, mid_lo) = if s == 0 { (None, b0) } else { (Some((s, per_lo, b0, b0 + 1)), b0 + 1) };
            let (tail, mid_hi) = if e == per_lo { (None, b1 + 1) } else { (Some((0, e, b1, b1 + 1)), b1) };
            head.into_iter().chain(Some((0, per_lo, mid_lo, mid_hi))).chain(tail).collect()
        };
        let mut parts = Vec::new();
        for (i_lo, i_hi, blk_lo, blk_hi) in windows {
            if i_lo >= i_hi || blk_lo >= blk_hi {
                continue;
            }
            let mut higher = Vec::with_capacity(1 + extra.len());
            if lg_hi > 0 {
                higher.push(Field::range(lg_hi, blk_lo, blk_hi, BLOCK_CELLS * c.hashes));
            }
            higher.extend(extra.iter().cloned());
            parts.push(Part { lo: i_lo << item_lg, hi: i_hi << item_lg, higher });
        }
        Ok(Tile { cut_lg, cut_cell, parts, base: (c.base + first * c.hashes) * BLOCK_CELLS, lift: 0 })
    }

    /// A 256-bit digest starting at rate byte `at`, over the `(level, query)`
    /// axes of the [`PATH_NODES`] class (level stride one instance, query
    /// stride `path_levels`).
    fn path(&self, at: usize) -> Result<Tile, String> {
        let (levels, queries) = (self.one().dims().path_levels as usize, self.one().dims().queries as usize);
        if levels == 0 || queries == 0 {
            return Err(format!("a tree with {levels} path levels and {queries} queries has no path nodes"));
        }
        Ok(Tile::rate_bits(
            at,
            DIGEST_BITS,
            vec![
                Field::new(self.one().dims().log_levels as usize, levels, BLOCK_CELLS),
                Field::new(self.one().dims().log_queries as usize, queries, BLOCK_CELLS * levels),
            ],
            self.lay.classes[PATH_NODES].base * BLOCK_CELLS,
        ))
    }

    /// `Path.Hashes` one level down: the same digest cells over node levels
    /// `[0, path_levels − 1)`, lifted one level so local level `d` reads node
    /// `(d − 1, q)`. The shift cannot be the offset (it would be
    /// `−BLOCK_CELLS` at node `(0, 0)`, flat instance 0), so it lives on the
    /// local side ([`HashLayout::lift`]).
    fn path_children(&self) -> Result<Tile, String> {
        let levels = self.one().dims().path_levels as usize;
        if levels < 2 {
            return Err(format!("Path.Children: a path of {levels} levels has no node above another"));
        }
        let mut t = self.path(0)?;
        t.parts[0].higher[0].extent = levels - 1;
        t.lift = 1usize << t.cut_lg;
        Ok(t)
    }

    /// **`SC.Accs`' tile**: lanes 0–3 at each real [`TRANSCRIPT`] block
    /// `j ≥ 1` that opens a call (`image.chained`), over `(bit, block j)` on
    /// the transcript's block axis, one part per maximal stretch of such
    /// blocks.
    fn accumulators(&self, image: &Image) -> Result<Tile, String> {
        let c = &self.lay.classes[TRANSCRIPT];
        let block = self.transcript_block_field();
        let mut parts: Vec<Part> = Vec::new();
        for j in (1..self.one().transcript_blocks).filter(|&j| image.chained[j]) {
            match parts.last_mut() {
                Some(p) if p.higher[0].extent == j => p.higher[0].extent += 1,
                _ => parts.push(Part { lo: 0, hi: DIGEST_BITS, higher: vec![Field::range(block.lg, j, j + 1, block.stride)] }),
            }
        }
        if parts.is_empty() {
            return Err("SC.Accs: no transcript block past the first opens a call".to_string());
        }
        Ok(Tile { parts, ..Tile::rate_bits(0, DIGEST_BITS, Vec::new(), c.base * BLOCK_CELLS) })
    }

    /// The transcript's block axis: `2^lg_h` instances per block (one at a
    /// single child; `K` rounded up at `K` children).
    fn transcript_block_field(&self) -> Field {
        let c = &self.lay.classes[TRANSCRIPT];
        let lg = morps_core::mle::log2_ceil(c.blocks);
        Field::new(lg, self.one().transcript_blocks, BLOCK_CELLS << c.lg_h)
    }
}

/// **`SC.Digests`' tile**: `accs`' parts one block back, on `Hashes`, lifted
/// one block so that local block `j` reads block `j − 1` (as
/// `Path.Children` is `Path.Hashes` lifted one level).
fn previous_digests(accs: Result<Tile, String>) -> Result<Tile, String> {
    let mut t = accs.map_err(|e| e.replace("SC.Accs", "SC.Digests"))?;
    for p in &mut t.parts {
        p.higher[0].lo -= 1;
        p.higher[0].extent -= 1;
    }
    t.lift = 1usize << t.cut_lg;
    Ok(t)
}

/// The local side of a piece: the map from the piece's box to its tile's
/// local index, `lift + Σ_f x_f · 2^{pos_f}` (`pos_f` the field's first
/// coordinate in the packing). With `lift = 0`,
/// `local_side(p, 0).eval_pair(p, ρ, r)` is `p.eval(ρ, r)`.
///
/// # Errors
///
/// A lift that carries the box out of the local index.
pub fn local_side(piece: &Accessor, lift: usize) -> Result<Accessor, String> {
    let mut pos = 0usize;
    let fields = piece
        .fields
        .iter()
        .map(|f| {
            let g = Field { stride: 1usize << pos, ..f.clone() };
            pos += f.lg;
            g
        })
        .collect();
    Accessor::new(pos, lift, fields)
}

/// A piece's weight at `(ρ, r)`: `piece.eval` when `lift = 0`, else the
/// pair `local_side(piece, lift).eval_pair(piece)`, i.e.
/// `Σ_x eq(ρ, lift + x) · eq(r, idx(x))` over the box.
///
/// # Panics
///
/// If the lift carries the box out of the local index ([`local_side`]).
#[cfg(any(test, feature = "testing"))]
pub fn piece_eval<R: Arith>(piece: &Accessor, lift: usize, rho: &[R], r: &[R]) -> R {
    if lift == 0 {
        return piece.eval(rho, r);
    }
    local_side(piece, lift).unwrap_or_else(|e| panic!("{e}")).eval_pair(piece, rho, r)
}

/// The dense weight [`piece_eval`] extends: `2^bits` entries, cell
/// `idx(x)` carrying `eq(ρ, lift + x)`.
#[cfg(any(test, feature = "testing"))]
pub fn piece_table(piece: &Accessor, lift: usize, rho: &[F128]) -> Vec<F128> {
    if lift == 0 {
        return piece.table(rho);
    }
    let local = local_side(piece, lift).unwrap_or_else(|e| panic!("{e}"));
    let eqt = eq_table(rho);
    let mut out = vec![F128::ZERO; 1usize << piece.bits];
    for ((_, l), (_, flat)) in local.cells().zip_eq_lazy(piece.cells()) {
        out[flat] += eqt[l];
    }
    out
}

/// One region's shape, between the byte layout and the accessors: a sum of
/// [`Part`]s over one local coordinate space and one in-block cell map.
#[derive(Clone, Debug)]
struct Tile {
    /// Padded width of the cut axis, the low block of every part's local
    /// point.
    cut_lg: usize,
    /// The cell inside a 4,096-cell block each value of the cut axis lands in;
    /// every part reads it over its own window.
    cut_cell: Vec<usize>,
    /// The parts, in local order: one local space and `cut_lg`, each its own
    /// window on the cut axis and ranges on the higher axes.
    parts: Vec<Part>,
    /// The flat index the local origin sits at — the class's first cell.
    base: usize,
    /// What the local index adds to a part's packed coordinate
    /// ([`HashLayout::lift`]).
    lift: usize,
}

/// One affine region of a [`Tile`], before the bit axis's lane cuts.
#[derive(Clone, Debug)]
struct Part {
    /// The part's window on the cut axis, `[lo, hi)`.
    lo: usize,
    /// …and its exclusive end.
    hi: usize,
    /// The axes above it, in point order, each over its own range.
    higher: Vec<Field>,
}

impl Tile {
    /// **The one-part tile of `n` rate bits** from rate byte `at` (`n` a
    /// power of two): the whole cut axis, bit `i` at
    /// `rate_bit_cell(at + i/8, i mod 8)`, and whole higher axes.
    fn rate_bits(at: usize, n: usize, higher: Vec<Field>, base: usize) -> Self {
        debug_assert!(n.is_power_of_two(), "a cut axis of {n} bits");
        let cut_cell = (0..n).map(|i| rate_bit_cell(at + i / 8, i % 8)).collect();
        Self { cut_lg: n.trailing_zeros() as usize, cut_cell, parts: vec![Part { lo: 0, hi: n, higher }], base, lift: 0 }
    }

    /// `cut_lg` plus the higher axes' padded widths.
    fn local_bits(&self) -> usize {
        let part = &self.parts[0];
        debug_assert!(
            self.parts.iter().all(|p| p.higher.iter().map(|f| f.lg).sum::<usize>() == part.higher.iter().map(|f| f.lg).sum::<usize>()),
            "a tile's parts share one local coordinate space"
        );
        self.cut_lg + part.higher.iter().map(|f| f.lg).sum::<usize>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keccak::classes::NODE_ABSORBED;
    use crate::keccak::region::fixtures::{
        DUPLEX_OPENING, duplex, duplex_events, duplex_image, duplex_layout, duplex_layout_at, duplex_layout_of_children, duplex_opening, expressible,
        expressible_on, measured_layout as measured, small_hiding_layout,
    };
    use morps_artifact::security::OpeningDims;

    /// A second opening shape, larger than the fixture's in every run:
    /// a row over three blocks, each full (a row always fills its last
    /// block); five queries, over three blocks, the last half-read; ten
    /// position bits, a ragged bit axis in a sixteen-wide one; twelve
    /// grind bits.
    const WIDE: OpeningDims = OpeningDims { width: 32, rounds: 3, row_rounds: 3, row: 24, log_domain: 10, n_queries: 5, grind_bits: 12, fold_grind_bits: 0 };

    /// **Two layouts stacked** (`docs/lowering.md` §5.2, G1–G4): each
    /// group's tiles read its own cells moved by its base, its classes and
    /// walk are its own, and each group keeps its own fixed claims and its
    /// own framing and label vectors.
    #[test]
    fn stacked_groups_keep_their_tiles_and_claims() {
        let parts = vec![small_hiding_layout(512), duplex_layout_of_children(&crate::keccak::region::fixtures::duplex_commitment(), &DUPLEX_OPENING, 2)];
        let h = HashLayout::stacked(parts.clone()).expect("two groups stack");
        let mut first = 0u32;
        for (g, part) in parts.iter().enumerate() {
            let a = h.lay.groups[g];
            assert_eq!(a.base % (1 << a.lg), 0, "group {g} aligned to its size");
            assert_eq!(h.groups[g].arity, part.groups[0].arity);
            for id in part.ids() {
                let at = TileId(first + id.0);
                assert_eq!(h.spec(at).class, a.first + part.spec(id).class, "{}: its group's class", part.spec(id).name);
                if !part.expressible(id) {
                    continue;
                }
                let moved: Vec<usize> = part.cells(id).unwrap().into_iter().map(|c| if c == usize::MAX { c } else { c + (a.base << STATE_VARS) }).collect();
                assert_eq!(h.cells(at).unwrap(), moved, "{}: its cells moved by its base", part.spec(id).name);
            }
            first += part.ids().count() as u32;
            let names =
                |l: &HashLayout, g: usize| super::super::fixed::specs(l).iter().filter(|s| s.group == g).map(|s| (s.kind, s.span, s.class)).collect::<Vec<_>>();
            let own: Vec<_> = names(part, 0).into_iter().map(|(k, sp, c)| (k, sp, c + a.first)).collect();
            assert_eq!(names(&h, g), own, "group {g}'s fixed claims are its own");
        }
        assert_eq!(super::super::fixed::vectors(&h).len(), 4, "a framing and a label vector a group");
        assert_eq!(h.slots(1), 1..3, "group 1's children by slot");
    }

    /// The layouts every structural test runs on: the measured shape, the
    /// small one at two openings, and the small one with a four-row leaf.
    fn all_layouts() -> Vec<HashLayout> {
        vec![measured(), duplex_layout(), duplex_layout_at(&WIDE), fold_layout()]
    }

    /// [`small_hiding_layout`] over a leaf of four 128-bit symbols: `ν =
    /// 2`, every round of [`DUPLEX_OPENING`] a row round.
    fn fold_layout() -> HashLayout {
        small_hiding_layout(4 * ELEM_BYTES)
    }

    /// **A layout whose tile would read a pad is refused**
    /// ([`HashLayout::tiles_read_no_pad`], which [`HashLayout::of_query`]
    /// runs): every fixture passes, and the same layouts with any one
    /// class's last real hash turned into a pad slot — the tiles still
    /// read it, being placed by the child's shape — are refused.
    #[test]
    fn a_tile_reading_a_pad_is_refused() {
        for h in all_layouts() {
            h.tiles_read_no_pad().expect("a fixture's tiles read no pad");
            for class in [PATH_NODES, LEAVES, TRANSCRIPT] {
                let mut fewer = h.clone();
                fewer.lay.classes[class].real -= 1;
                let err = fewer.tiles_read_no_pad().expect_err("a tile reads the last real hash");
                assert!(err.contains("a pad"), "class {class}: {err}");
            }
        }
    }
    use morps_core::F128;
    use morps_core::mle::eval_mle;
    use morps_core::sym::{Counted, Counting};
    use morps_core::testing::SplitMix;
    use morps_field::eq_table;
    use std::collections::{BTreeSet, HashSet};

    /// Every piece of one region evaluated at one random point, as
    /// circuit multiplications — a lifted tile's as its pair.
    fn count_muls(pieces: &[Accessor], lift: usize, seed: u64) -> usize {
        let mut rng = SplitMix(seed);
        let rho: Vec<Counted> = rng.point(pieces[0].local_bits()).into_iter().map(Counted).collect();
        let r: Vec<Counted> = rng.point(pieces[0].bits).into_iter().map(Counted).collect();
        Counting::reset();
        for p in pieces {
            let _ = piece_eval(p, lift, &rho, &r);
        }
        Counting::total()
    }

    /// The census: what the byte placement (`docs/hash-function.md` §4.1)
    /// costs per region at the measured shape (`docs/hash-layout.md` §7.2).
    /// Run with `cargo test -p morps-iop region -- --nocapture`.
    #[test]
    fn census() {
        let h = measured();
        println!(
            "\nhash layout: nu = {}, bits = {}, {} instances, {} path levels x {} queries, \
             {} transcript blocks",
            h.lay.nu,
            h.bits,
            h.lay.instances,
            h.groups[0].dims().path_levels,
            h.groups[0].dims().queries,
            h.groups[0].transcript_blocks
        );
        println!("\n{:<22} {:>6} {:>6} {:>10} {:>7} {:>8}", "region", "pieces", "local", "cells", "states", "muls");
        let (mut all_pieces, mut all_states, mut all_muls) = (0usize, 0usize, 0usize);
        for region in h.ids() {
            let Ok(pieces) = h.pieces(region) else {
                println!("{:<22} {:>6}   not expressible on this layout", h.spec(region).name, "—");
                continue;
            };
            let states: usize =
                pieces.iter().map(|a| morps_cart::affine::live(&morps_cart::affine::Affine::Map((**a).clone())).expect("inside the walk's bounds")).sum();
            let cells: usize = pieces.iter().map(|a| a.cells().count()).sum();
            let muls = count_muls(&pieces, h.lift(region).unwrap(), 0xC0FFEE);
            println!("{:<22} {:>6} {:>6} {:>10} {:>7} {:>8}", h.spec(region).name, pieces.len(), h.local_bits(region).unwrap(), cells, states, muls);
            all_pieces += pieces.len();
            all_states += states;
            all_muls += muls;
        }
        println!("{:<22} {:>6} {:>6} {:>10} {:>7} {:>8}\n", "total", all_pieces, "", "", all_states, all_muls);
        // The piece counts the landed byte placement has; a change here
        // is a change to where the bytes sit, not a refactor.
        for (region, want) in expressible(&h.groups[0].reads).into_iter().zip_eq([1, 1, 1, 2, 4, 1, 4, 4, 1]) {
            assert_eq!(h.pieces(region).unwrap().len(), want, "{}", h.spec(region).name);
        }

        // **The opening's two tiles**, on the one layout that carries
        // them: the duplex fixture. The row's eight elements span lanes
        // 0–15, the whole payload, cut at the three word gaps they cross;
        // the query bits are one piece per half — lanes 0 and 2 of the
        // run's blocks.
        let d = duplex_layout();
        for (region, want) in [(d.groups[0].reads.u, 4), (d.groups[0].reads.positions, 2)] {
            let pieces = d.pieces(region).unwrap();
            let states: usize =
                pieces.iter().map(|a| morps_cart::affine::live(&morps_cart::affine::Affine::Map((**a).clone())).expect("inside the walk's bounds")).sum();
            let cells: usize = pieces.iter().map(|a| a.cells().count()).sum();
            println!(
                "{:<22} {:>6} {:>6} {:>10} {:>7} {:>8}   (the duplex fixture, nu = {})",
                d.spec(region).name,
                pieces.len(),
                d.local_bits(region).unwrap(),
                cells,
                states,
                count_muls(&pieces, d.lift(region).unwrap(), 0xC0FFEE),
                d.lay.nu
            );
            assert_eq!(pieces.len(), want, "{}", h.spec(region).name);
        }
    }

    /// The derivation against the specification, at every shape.
    #[test]
    fn pieces_are_the_regions_cells() {
        for h in all_layouts() {
            for region in expressible_on(&h) {
                let spec = h.cells(region).unwrap();
                let lift = h.lift(region).unwrap();
                let mut got = vec![usize::MAX; spec.len()];
                for a in h.pieces(region).unwrap() {
                    assert_eq!(a.bits, h.bits);
                    assert_eq!(a.local_bits(), h.local_bits(region).unwrap());
                    for (local, flat) in a.cells() {
                        assert_eq!(flat >> h.bits, 0, "{} escapes the index", h.spec(region).name);
                        got[local + lift] = flat;
                    }
                }
                assert_eq!(got, spec, "{}", h.spec(region).name);
            }
        }
    }

    /// **Several children's layouts** (`docs/recursion.md`
    /// §10.1): the duplex shape and the folding one at two children, and
    /// the duplex one at three — a child axis whose extent is not its
    /// padded width.
    fn children_layouts() -> Vec<HashLayout> {
        let mut hiding = crate::keccak::region::fixtures::duplex_commitment();
        hiding.classes[LEAVES].payload_len = 4 * ELEM_BYTES;
        hiding.classes[LEAVES].salt = crate::keccak::sponge::Salt::Salted;
        vec![
            duplex_layout_of_children(&crate::keccak::region::fixtures::duplex_commitment(), &DUPLEX_OPENING, 2),
            duplex_layout_of_children(&hiding, &DUPLEX_OPENING, 2),
            duplex_layout_of_children(&crate::keccak::region::fixtures::duplex_commitment(), &DUPLEX_OPENING, 3),
        ]
    }

    /// The derivation against the specification with a child axis: every tile
    /// of a layout of two and of three children is its pieces as a map, each
    /// gained exactly the child's coordinates, and child `c`'s cells are child
    /// 0's moved by `c` times one child's axis (`docs/recursion.md` §10.1).
    #[test]
    fn pieces_are_the_regions_cells_of_several_children() {
        for h in children_layouts() {
            let mut one = h.clone();
            one.groups[0].arity = 1;
            (one.tiles, one.groups[0].reads) = one.read_tiles(&duplex().image).unwrap();
            let lg_k = h.groups[0].lg_k();
            for region in expressible_on(&h) {
                let spec = h.cells(region).unwrap();
                let lift = h.lift(region).unwrap();
                let mut got = vec![usize::MAX; spec.len()];
                for a in h.pieces(region).unwrap() {
                    assert_eq!(a.local_bits(), h.local_bits(region).unwrap());
                    for (local, flat) in a.cells() {
                        assert_eq!(flat >> h.bits, 0, "{} escapes the index", h.spec(region).name);
                        got[local + lift] = flat;
                    }
                }
                assert_eq!(got, spec, "{} of {} children", h.spec(region).name, h.groups[0].arity);
                // One child's tile, on the same instance axis, and the
                // child axis on top of it.
                let mut base = one.cells(region).unwrap();
                // `PCS.Sel`'s bit axis also holds the child's bits above a
                // position's, and may be wider than one child's: one
                // child's tile on the wider axis, zeros above its bits.
                if region == h.groups[0].reads.positions {
                    let log_n = h.groups[0].query.log_domain as usize;
                    let [b1, bk] = [log_n, log_n + lg_k].map(morps_core::mle::log2_ceil);
                    base = (0..base.len() << (bk - b1))
                        .map(|i| {
                            let (bit, rest) = (i & ((1 << bk) - 1), i >> bk);
                            if bit < 1 << b1 { base[bit | (rest << b1)] } else { usize::MAX }
                        })
                        .collect();
                }
                assert_eq!(spec.len(), base.len() << lg_k, "{}: the child's coordinates", h.spec(region).name);
                let step = BLOCK_CELLS << h.lay.groups[0].lg_copy;
                for c in 0..1usize << lg_k {
                    for (i, &cell) in base.iter().enumerate() {
                        let want = if c < h.groups[0].arity && cell != usize::MAX { cell + c * step } else { usize::MAX };
                        assert_eq!(spec[i + c * base.len()], want, "{} child {c} local {i}", h.spec(region).name);
                    }
                }
            }
            the_pieces_sum_on(&h);
        }
    }

    /// The sum of the pieces' closed forms is the multilinear extension
    /// of the region's dense weight — the property a consumer batches on.
    #[test]
    fn the_pieces_sum_to_the_regions_weight() {
        for h in [duplex_layout(), duplex_layout_at(&WIDE)] {
            the_pieces_sum_on(&h);
        }
    }

    fn the_pieces_sum_on(h: &HashLayout) {
        for (seed, &region) in expressible_on(h).iter().enumerate() {
            let pieces = h.pieces(region).unwrap();
            let mut rng = SplitMix(seed as u64 + 700);
            let rho = rng.point(h.local_bits(region).unwrap());
            let r = rng.point(h.bits);
            let eqt = eq_table(&rho);
            let mut table = vec![F128::ZERO; 1usize << h.bits];
            for (local, &flat) in h.cells(region).unwrap().iter().enumerate() {
                if flat != usize::MAX {
                    table[flat] += eqt[local];
                }
            }
            let want = eval_mle(&table, &r);
            let lift = h.lift(region).unwrap();
            let got = pieces.iter().fold(F128::ZERO, |a, p| a + piece_eval(p, lift, &rho, &r));
            assert_eq!(got, want, "{}", h.spec(region).name);
            // …and the dense side of the same weight.
            let mut dense = vec![F128::ZERO; 1usize << h.bits];
            for p in &pieces {
                for (o, v) in dense.iter_mut().zip(piece_table(p, lift, &rho)) {
                    *o += v;
                }
            }
            assert_eq!(dense, table, "{}: piece_table", h.spec(region).name);
        }
    }

    /// The node placement decision, as arithmetic: node `(d, q)` is hash
    /// `path_levels·q + d`, and its bit `i` is [`rate_bit_cell`] of the
    /// digest's byte offset.
    #[test]
    fn path_nodes_are_dense_level_fastest() {
        let h = measured();
        let (levels, base) = (h.groups[0].dims().path_levels as usize, h.lay.classes[PATH_NODES].base);
        let spec = h.cells(h.groups[0].reads.node_digest).unwrap();
        let lg_level = h.groups[0].dims().log_levels as usize;
        for &(d, q, i) in &[(0usize, 0usize, 0usize), (1, 0, 7), (0, 1, 255), (levels - 1, 3, 129)] {
            let local = i | (d << 8) | (q << (8 + lg_level));
            let want = (base + levels * q + d) * BLOCK_CELLS + rate_bit_cell(i / 8, i % 8);
            assert_eq!(spec[local], want, "node ({d}, {q}) bit {i}");
        }
        // Dense packing: the nodes are the class window's first
        // `levels · queries` instances, with no gaps.
        let used: BTreeSet<usize> = spec.iter().filter(|&&c| c != usize::MAX).map(|c| c / BLOCK_CELLS).collect();
        let nodes = levels * h.groups[0].dims().queries as usize;
        assert_eq!(used, (base..base + nodes).collect::<BTreeSet<_>>());
        assert!(nodes <= h.lay.classes[PATH_NODES].hashes, "the nodes fit the class window");
    }

    /// `Path.Children` is `Path.Hashes` one hash back along the level axis,
    /// from level 1, checked against the other tile's spec cell for cell at
    /// both shapes; and its one piece is `Path.Hashes`' box over the first
    /// `path_levels − 1` levels, lifted one level of the local packing.
    #[test]
    fn path_children_is_path_hashes_one_level_down() {
        for h in [measured(), duplex_layout()] {
            let (levels, queries) = (h.groups[0].dims().path_levels as usize, h.groups[0].dims().queries as usize);
            let (lg_l, lg_q) = (h.groups[0].dims().log_levels as usize, h.groups[0].dims().log_queries as usize);
            assert!(levels >= 2, "the fixture has a node above another");
            assert_eq!(h.lay.classes[PATH_NODES].base, 0, "the class is at instance 0");
            assert_eq!(h.local_bits(h.groups[0].reads.node_child), h.local_bits(h.groups[0].reads.node_digest));
            let child = h.cells(h.groups[0].reads.node_child).unwrap();
            let node = h.cells(h.groups[0].reads.node_digest).unwrap();
            let at = |b: usize, d: usize, q: usize| b | (d << 8) | (q << (8 + lg_l));
            for q in 0..1usize << lg_q {
                for d in 0..1usize << lg_l {
                    for b in [0usize, 1, 63, 64, 200, 255] {
                        let want = if d >= 1 && d < levels && q < queries { node[at(b, d - 1, q)] } else { usize::MAX };
                        assert_eq!(child[at(b, d, q)], want, "bit {b}, level {d}, query {q}");
                    }
                }
            }
            let real = child.iter().filter(|&&c| c != usize::MAX).count();
            assert_eq!(real, DIGEST_BITS * (levels - 1) * queries, "exactly the real children");

            // One piece: the digest run over levels [0, L − 1), at the
            // class base, lifted one level.
            let pieces = h.pieces(h.groups[0].reads.node_child).unwrap();
            assert_eq!(pieces.len(), 1);
            let p = &pieces[0];
            assert_eq!(p.offset, 0, "the piece starts at node (0, 0)'s first cell");
            assert_eq!((p.fields[1].lo, p.fields[1].extent), (0, levels - 1));
            assert_eq!(p.fields[1].stride, BLOCK_CELLS);
            assert_eq!(h.lift(h.groups[0].reads.node_child).unwrap(), 1 << 8, "one level");
            for region in expressible(&h.groups[0].reads) {
                if region != h.groups[0].reads.node_child {
                    assert_eq!(h.lift(region).unwrap(), 0, "{} is not lifted", h.spec(region).name);
                }
            }
        }
        // **What the lift costs a verifier**, at the small fixture: the
        // tile's whole weight at a random `(ρ, r)`, and the instance half
        // a selector terminal evaluates, against `Path.Hashes`' own.
        // Printed, not pinned. Run with `-- --nocapture`.
        let h = duplex_layout();
        let mut row = Vec::new();
        for region in [h.groups[0].reads.node_digest, h.groups[0].reads.node_child] {
            let pieces = h.pieces(region).unwrap();
            let lift = h.lift(region).unwrap();
            let whole = count_muls(&pieces, lift, 0xC41D);
            let p = &pieces[0];
            let (low, high) = p.split(STATE_VARS).unwrap();
            let k = low.local_bits();
            let mut rng = SplitMix(0xC41E);
            let rho: Vec<Counted> = rng.point(p.local_bits() - k).into_iter().map(Counted).collect();
            let r: Vec<Counted> = rng.point(h.lay.nu).into_iter().map(Counted).collect();
            Counting::reset();
            if lift == 0 {
                let _ = high.eval(&rho, &r);
            } else {
                let (_, l_high) = local_side(p, lift).unwrap().split(k).unwrap();
                let _ = l_high.eval_pair(&high, &rho, &r);
            }
            row.push(format!("{} {whole} whole, {} instance half", h.spec(region).name, Counting::total()));
        }
        println!("small fixture, verifier multiplications: {}", row.join("; "));

        // A path of one level has no child inside the tile, and the tile
        // is refused by every entry point alike.
        let h = crate::keccak::region::fixtures::one_level_layout();
        assert!(!h.expressible(h.groups[0].reads.node_child), "expressible agrees with local_bits");
        let err = h.local_bits(h.groups[0].reads.node_child).unwrap_err();
        assert!(err.starts_with("Path.Children"), "{err}");
        assert!(matches!(h.pieces(h.groups[0].reads.node_child), Err(e) if e.starts_with("Path.Children")));
        assert!(!expressible_on(&h).contains(&h.groups[0].reads.node_child));
    }

    /// The two preimage halves sit at rate bytes 0 and 32, and their bits are
    /// those offsets' cells. The pair costs three pieces: the left spans words
    /// 0–3, one run; the right crosses the lane-4/lane-5 word gap after 64
    /// bits.
    #[test]
    fn preimage_halves_are_at_bytes_zero_and_thirty_two() {
        assert_eq!(LEFT_BYTE + 2 * (DIGEST_BITS / 8), NODE_ABSORBED);
        assert_eq!((LEFT_BYTE, RIGHT_BYTE), (0, 32));
        let h = measured();
        let spec_l = h.cells(h.groups[0].reads.node_left).unwrap();
        let spec_r = h.cells(h.groups[0].reads.node_right).unwrap();
        let base = h.lay.classes[PATH_NODES].base * BLOCK_CELLS;
        for i in 0..DIGEST_BITS {
            assert_eq!(spec_l[i], base + rate_bit_cell(LEFT_BYTE + i / 8, i % 8));
            assert_eq!(spec_r[i], base + rate_bit_cell(RIGHT_BYTE + i / 8, i % 8));
        }
        let left = h.pieces(h.groups[0].reads.node_left).unwrap();
        assert_eq!(left.len(), 1);
        assert_eq!((left[0].fields[0].lo, left[0].fields[0].extent), (0, 256));
        assert_eq!(left[0].offset, base);
        let right = h.pieces(h.groups[0].reads.node_right).unwrap();
        assert_eq!(right.len(), 2);
        assert_eq!((right[0].fields[0].lo, right[0].fields[0].extent), (0, 64));
        assert_eq!((right[1].fields[0].lo, right[1].fields[0].extent), (64, 256));
        assert_eq!(right[0].offset, base + 64 * 4);
    }

    /// `PCS.Cols` is a box in `(bit, element, query)`: symbol `e` at block
    /// `e >> 3`, in-block lanes `2(e & 7)`, `2(e & 7) + 1`; the only break is
    /// the in-block lane crossing.
    #[test]
    fn pcs_cols_is_the_leaf_symbols() {
        let h = measured();
        let c = &h.lay.classes[LEAVES];
        let rows = c.payload_len / 16;
        let (queries, lg_q) = (h.groups[0].dims().queries as usize, h.groups[0].dims().log_queries as usize);
        let lg_e = morps_core::mle::log2_ceil(rows);
        assert_eq!(h.local_bits(h.groups[0].reads.payload).unwrap(), 7 + lg_e + lg_q);

        let spec = h.cells(h.groups[0].reads.payload).unwrap();
        let mut seen = 0usize;
        for q in 0..queries {
            for e in 0..rows {
                let inst = c.base + (e / 8) * c.hashes + q;
                for bit in 0..128 {
                    let local = bit | ((e & 7) << 7) | ((e >> 3) << 10) | (q << (7 + lg_e));
                    let want = inst * BLOCK_CELLS + rate_bit_cell(16 * (e % 8) + bit / 8, bit % 8);
                    assert_eq!(spec[local], want, "query {q} symbol {e} bit {bit}");
                    seen += 1;
                }
            }
        }
        // …and nothing else: the region is exactly the real symbols.
        assert_eq!(spec.iter().filter(|&&c| c != usize::MAX).count(), seen);
        assert_eq!(seen, 128 * rows * queries);
    }

    /// `PCS.Caps` is a box in `(bit, entry)` on the transcript: entry `i` at
    /// slots `2(i mod 4)` and `2(i mod 4) + 1` of block `cap.start + i/4`, the
    /// block after the opening's. 256 entries over 64 blocks at the measured
    /// shape; two entries, half a block, at the duplex fixture.
    #[test]
    fn pcs_caps_is_the_cap_entries() {
        for h in [measured(), duplex_layout()] {
            let base = h.lay.classes[TRANSCRIPT].base;
            let entries = 1usize << h.groups[0].dims().cap_depth;
            let cap = run(&h, h.groups[0].reads.cap);
            assert_eq!(cap.items, entries, "the cap is the commitment's");
            assert_eq!(cap.blocks(), h.groups[0].framing.key + 1..h.groups[0].framing.key + 1 + entries.div_ceil(4));
            assert_eq!(h.local_bits(h.groups[0].reads.cap).unwrap(), 8 + h.groups[0].dims().cap_depth as usize);

            let spec = h.cells(h.groups[0].reads.cap).unwrap();
            for i in 0..entries {
                let s = 2 * (i % 4);
                let inst = base + cap.first + i / 4;
                for bit in 0..DIGEST_BITS {
                    let local = bit | (i << 8);
                    let want = inst * BLOCK_CELLS + rate_bit_cell(16 * s + bit / 8, bit % 8);
                    assert_eq!(spec[local], want, "entry {i} bit {bit}");
                }
            }
            assert_eq!(spec.iter().filter(|&&c| c != usize::MAX).count(), DIGEST_BITS * entries, "the region is exactly the cap entries");
        }
    }

    /// **A cap not where the tiles read it is refused**: one run of
    /// entries from slot 0 of a block, four to a block. A wide item opens a
    /// block of its own, so a message before the cap moves it to a later
    /// block, still from slot 0; a run one element late starts at slot 1
    /// and is refused.
    #[test]
    fn a_misplaced_cap_is_refused() {
        let mut late = duplex_events();
        late.insert(0, morps_core::trace::Event::ReadMsg { tag: 0x04, arity: 1 });
        let moved = Run::sent(&duplex_image(late), &(1..5), CapMsg::ARITY).expect("the cap after a message is placed");
        assert!(moved.first > 1 && moved.items == 2, "{moved:?}");
        let err = Run::sent(&duplex_image(duplex_events()), &(1..5), CapMsg::ARITY).unwrap_err();
        assert!(err.contains("atom 0 of the run lands"), "{err}");
    }

    /// Every piece of every expressible region factors across the block
    /// boundary (`super::select`'s demand), which is what makes the
    /// selector sumcheck `ν` rounds long rather than `ν + 12`: the split
    /// is a whole number of blocks plus an in-block cell, and the eval
    /// factorises, a lifted tile's too.
    #[test]
    fn every_piece_factors_at_the_block_boundary() {
        for (li, h) in all_layouts().into_iter().enumerate() {
            for (ri, region) in expressible_on(&h).into_iter().enumerate() {
                let mut rng = SplitMix(0x5E1EC7 ^ ((li * 16 + ri) as u64));
                let rho = rng.point(h.local_bits(region).unwrap());
                let r = rng.point(h.bits);
                for (pi, piece) in h.pieces(region).unwrap().into_iter().enumerate() {
                    let (low, high) = piece.split(STATE_VARS).unwrap_or_else(|e| panic!("{}: {e}", h.spec(region).name));
                    assert_eq!(low.bits, STATE_VARS);
                    assert_eq!(high.bits, h.lay.nu);
                    let k = low.local_bits();
                    assert_eq!(
                        piece.eval(&rho, &r),
                        low.eval(&rho[..k], &r[..STATE_VARS]) * high.eval(&rho[k..], &r[STATE_VARS..]),
                        "{} piece {pi}",
                        h.spec(region).name
                    );
                    // A lifted tile factors the same way, its instance
                    // half the pair `terms_of` carries.
                    let lift = h.lift(region).unwrap();
                    if lift != 0 {
                        let (l_low, l_high) = local_side(&piece, lift).unwrap().split(k).unwrap();
                        assert_eq!(l_low.offset, 0, "{}: the lift is above the cut", h.spec(region).name);
                        assert_eq!(
                            piece_eval(&piece, lift, &rho, &r),
                            low.eval(&rho[..k], &r[..STATE_VARS]) * l_high.eval_pair(&high, &rho[k..], &r[STATE_VARS..]),
                            "{} piece {pi}, lifted",
                            h.spec(region).name
                        );
                    }
                }
            }
        }
    }

    /// `SC.Messages` breaks where the *word* index leaves a run: every 320
    /// rate bits, since a `y`-row is five lanes stored in eight words.
    /// Two of the three breaks land inside an element — 2 and 7 — and the
    /// third falls between elements 4 and 5, but on the combined rate-bit
    /// axis it costs a piece either way.
    #[test]
    fn sc_messages_breaks_where_the_words_do() {
        let h = measured();
        let pieces = h.pieces(h.groups[0].reads.duplex_msgs).unwrap();
        let cuts: Vec<(usize, usize)> = pieces.iter().map(|p| (p.fields[0].lo, p.fields[0].extent)).collect();
        assert_eq!(cuts, vec![(0, 320), (320, 640), (640, 960), (960, 1024)]);
        assert_eq!((ELEM_SLOTS, ELEM_BITS), (8, 128));
        let split: Vec<usize> = cuts[1..].iter().filter(|&&(lo, _)| lo % ELEM_BITS != 0).map(|&(lo, _)| lo / ELEM_BITS).collect();
        assert_eq!(split, vec![2, 7], "these are the elements a word gap straddles");
        let lg_blocks = morps_core::mle::log2_ceil(h.groups[0].transcript_blocks);
        assert_eq!(h.local_bits(h.groups[0].reads.duplex_msgs).unwrap(), 7 + 3 + lg_blocks);
        // The elements are disjoint and cover the aligned rate only.
        let flat: HashSet<usize> = h.cells(h.groups[0].reads.duplex_msgs).unwrap().into_iter().filter(|&c| c != usize::MAX).collect();
        assert_eq!(flat.len(), ELEM_SLOTS * ELEM_BITS * h.groups[0].transcript_blocks);
    }

    /// Every tile is expressible on a layout with two path levels, and
    /// `expressible` and `local_bits` agree.
    #[test]
    fn every_tile_is_expressible() {
        for h in all_layouts() {
            assert_eq!(expressible_on(&h), h.ids().collect::<Vec<_>>(), "every tile");
            for region in h.ids() {
                assert_eq!(h.local_bits(region).is_ok(), h.expressible(region), "{}", h.spec(region).name);
            }
        }
    }

    /// **`Leaf.Hashes` is each leaf's digest at its last block**: bit `i`
    /// of query `q`'s leaf is rate bit `i` of `Y` at instance `base +
    /// (blocks − 1)·hashes + q`, over `(bit, query)` — one piece, the
    /// query axis one instance a step, at every shape and salted or not.
    #[test]
    fn leaf_hashes_are_the_leaves_last_outputs() {
        for h in all_layouts().into_iter().chain([small_hiding_layout(16), small_hiding_layout(400)]) {
            let c = &h.lay.classes[LEAVES];
            let (queries, lg_q) = (h.groups[0].dims().queries as usize, h.groups[0].dims().log_queries as usize);
            assert!(h.expressible(h.groups[0].reads.digest));
            assert_eq!(h.local_bits(h.groups[0].reads.digest).unwrap(), 8 + lg_q);
            let spec = h.cells(h.groups[0].reads.digest).unwrap();
            let last = c.base + (c.blocks - 1) * c.hashes;
            for q in 0..queries {
                for bit in 0..DIGEST_BITS {
                    let want = (last + q) * BLOCK_CELLS + rate_bit_cell(bit / 8, bit % 8);
                    assert_eq!(spec[bit | (q << 8)], want, "leaf {q} bit {bit}");
                }
            }
            assert_eq!(spec.iter().filter(|&&c| c != usize::MAX).count(), DIGEST_BITS * queries);
            let pieces = h.pieces(h.groups[0].reads.digest).unwrap();
            assert_eq!(pieces.len(), 1, "lanes 0–3 are one run of words");
            assert_eq!(pieces[0].offset, last * BLOCK_CELLS);
            assert_eq!((pieces[0].fields[1].extent, pieces[0].fields[1].stride), (queries, BLOCK_CELLS));
        }
    }

    /// A transcript operand's run ([`TileSpec::run`]).
    fn run(h: &HashLayout, id: TileId) -> Run {
        h.spec(id).run.expect("a transcript operand's tile")
    }

    /// The runs are read off the image, and at the fixture they are where
    /// [`crate::keccak::region::fixtures::duplex_events`]' and
    /// [`crate::keccak::region::fixtures::duplex_opening`]'s tables say: the cap at
    /// block 1, half filling it; the row at block 19, filling it; the nonce's
    /// high half at slot 2 of block 20, after the accumulator; the queries in
    /// `Hashes` blocks 20 and 21, the first carrying the grind bits in its
    /// lane 1. The shift is on the wide calls' later blocks alone.
    #[test]
    fn the_fixtures_runs_are_where_the_schedule_puts_them() {
        let h = duplex_layout();
        let (cap, u, sel) = (run(&h, h.groups[0].reads.cap), run(&h, h.groups[0].reads.u), run(&h, h.groups[0].reads.positions));
        assert_eq!((cap.blocks(), cap.items, h.groups[0].framing.key), (1..2, 2, 0));
        assert_eq!((h.groups[0].transcript_blocks, h.lay.nu), (22, 6), "twenty-two blocks on a 2^6 axis");
        assert_eq!((u.blocks(), u.items, sel.blocks(), sel.items, (h.groups[0].query.log_domain as usize)), (19..20, 8, 20..22, 3, 3));
        assert_eq!(h.lay.classes[TRANSCRIPT].shifted, [1..2, 11..13, 19..20], "the opening's call, the ring switch, the row");
        let g = DUPLEX_OPENING.grind_bits as usize;
        assert_eq!(
            h.groups[0].zeros,
            [
                ZeroRun { side: Side::Preimages, blocks: 20..21, bits: 320..384 },
                ZeroRun { side: Side::Hashes, blocks: sel.first..sel.first + 1, bits: 64..64 + g },
            ],
            "the nonce's high half, and the grind on query 0's block"
        );
        assert_eq!(u.items, DUPLEX_OPENING.row);
        // And an opening whose row is not from slot 0 is refused rather
        // than placed: the row three elements late starts nowhere near a
        // block head.
        let bent = duplex_opening().opening;
        let m = bent.message().clone();
        let err = Run::sent(&duplex().image, &(m.start as usize + 3..m.end as usize + 3), 1).unwrap_err();
        assert!(err.contains("of the run lands"), "{err}");
    }

    /// **`PCS.Row` is the row's elements**: element `e` at slot `e mod 8`
    /// of transcript block `row.start + e/8`, lanes `2(e mod 8)` and
    /// `2(e mod 8) + 1`, over `(bit, element)` — and nothing else.
    #[test]
    fn pcs_row_is_the_row_elements() {
        for h in [duplex_layout(), duplex_layout_at(&WIDE)] {
            let u = run(&h, h.groups[0].reads.u);
            let base = h.lay.classes[TRANSCRIPT].base;
            let lg_e = morps_core::mle::log2_ceil(u.items);
            assert_eq!(h.local_bits(h.groups[0].reads.u).unwrap(), 7 + lg_e);
            let spec = h.cells(h.groups[0].reads.u).unwrap();
            for e in 0..u.items {
                let inst = base + u.first + e / 8;
                for bit in 0..128 {
                    let want = inst * BLOCK_CELLS + rate_bit_cell(16 * (e % 8) + bit / 8, bit % 8);
                    assert_eq!(spec[bit | (e << 7)], want, "row element {e} bit {bit}");
                }
            }
            assert_eq!(spec.iter().filter(|&&c| c != usize::MAX).count(), 128 * u.items);
        }
    }

    /// **`PCS.Sel` is the query positions' bits**: bit `b < log n` of
    /// query `k` is bit `b` of lane `2(k mod 2)` of `Y` at transcript
    /// block `sel.start + k/2`, over `(bit, query)` — the low `log n`
    /// bits of the challenge's low word, and nothing else.
    #[test]
    fn pcs_sel_is_the_query_bits() {
        for h in [duplex_layout(), duplex_layout_at(&WIDE)] {
            let (sel, log_n) = (run(&h, h.groups[0].reads.positions), (h.groups[0].query.log_domain as usize));
            let base = h.lay.classes[TRANSCRIPT].base;
            let lg_b = morps_core::mle::log2_ceil(log_n);
            let lg_q = morps_core::mle::log2_ceil(sel.items);
            assert_eq!(h.local_bits(h.groups[0].reads.positions).unwrap(), lg_b + lg_q);
            let spec = h.cells(h.groups[0].reads.positions).unwrap();
            for k in 0..sel.items {
                let inst = base + sel.first + k / 2;
                for b in 0..log_n {
                    let want = inst * BLOCK_CELLS + rate_bit_cell(16 * (k % 2) + b / 8, b % 8);
                    assert_eq!(spec[b | (k << lg_b)], want, "query {k} bit {b}");
                }
            }
            assert_eq!(spec.iter().filter(|&&c| c != usize::MAX).count(), log_n * sel.items);
            // Every block it reads is a real transcript output.
            assert!(sel.blocks().end <= h.groups[0].transcript_blocks, "the query run is inside the real blocks");
        }
    }

    /// **`SC.Accs` and `SC.Digests` read one box**: local `(bit, block j)`
    /// over the blocks `j ≥ 1` that open a call, one part per stretch of
    /// them; `SC.Accs` lands at lanes 0–3 of `Preimages` at block `j`,
    /// `SC.Digests` at lanes 0–3 of `Y` at block `j − 1`, at both duplex
    /// shapes and at two and three children.
    #[test]
    fn the_accumulator_pair_shares_its_box() {
        for h in [duplex_layout(), duplex_layout_at(&WIDE)].into_iter().chain(children_layouts()) {
            let c = &h.lay.classes[TRANSCRIPT];
            let lg_t = log2_ceil(c.blocks);
            assert_eq!(h.local_bits(h.groups[0].reads.duplex_accs).unwrap(), 8 + lg_t + h.groups[0].lg_k());
            assert_eq!((h.lift(h.groups[0].reads.duplex_accs).unwrap(), h.lift(h.groups[0].reads.duplex_digests).unwrap()), (0, 1 << 8));
            let (accs, digests) = (h.cells(h.groups[0].reads.duplex_accs).unwrap(), h.cells(h.groups[0].reads.duplex_digests).unwrap());
            // The blocks past the first that the shift skips are the ones
            // that open a call ([`Layout::with_calls`]).
            let opens: Vec<usize> = (1..c.blocks).filter(|j| !c.shifted.iter().any(|r| r.contains(j))).collect();
            for k in 0..h.groups[0].arity {
                for j in 0..1usize << lg_t {
                    for bit in [0usize, 63, 64, 255] {
                        let local = bit | (j << 8) | (k << (8 + lg_t));
                        let cell = rate_bit_cell(bit / 8, bit % 8);
                        let (want_a, want_d) = if opens.contains(&j) {
                            let child = k << h.lay.groups[0].lg_copy;
                            (((child + c.instance(j, 0)) << STATE_VARS) + cell, ((child + c.instance(j - 1, 0)) << STATE_VARS) + cell)
                        } else {
                            (usize::MAX, usize::MAX)
                        };
                        assert_eq!((accs[local], digests[local]), (want_a, want_d), "child {k} block {j} bit {bit}");
                    }
                }
            }
            let stretches = opens.iter().zip(opens.iter().skip(1)).filter(|(a, b)| **b != **a + 1).count() + 1;
            assert_eq!(h.pieces(h.groups[0].reads.duplex_accs).unwrap().len(), stretches, "one piece a stretch");
        }
    }

    /// The sides and classes the figure assigns.
    #[test]
    fn sides_and_classes() {
        let h = duplex_layout();
        let at = |id| (h.spec(id).name, h.spec(id).side, h.spec(id).class);
        let r = &h.groups[0].reads;
        assert_eq!(at(r.node_digest), ("Path.Hashes", Side::Hashes, PATH_NODES));
        assert_eq!(at(r.node_child), ("Path.Children", Side::Hashes, PATH_NODES));
        assert_eq!(at(r.node_left), ("Path.Preimages.left", Side::Preimages, PATH_NODES));
        assert_eq!(at(r.node_right), ("Path.Preimages.right", Side::Preimages, PATH_NODES));
        assert_eq!(at(r.duplex_msgs), ("SC.Messages", Side::Preimages, TRANSCRIPT));
        assert_eq!(at(r.duplex_challenges), ("SC.Challenges", Side::Hashes, TRANSCRIPT));
        assert_eq!(at(r.duplex_accs), ("SC.Accs", Side::Preimages, TRANSCRIPT));
        assert_eq!(at(r.duplex_digests), ("SC.Digests", Side::Hashes, TRANSCRIPT));
        assert_eq!(at(r.payload), ("PCS.Cols", Side::Preimages, LEAVES));
        assert_eq!(at(r.cap), ("PCS.Caps", Side::Preimages, TRANSCRIPT));
        assert_eq!(at(r.u), ("PCS.Row", Side::Preimages, TRANSCRIPT));
        assert_eq!(at(r.positions), ("PCS.Sel", Side::Hashes, TRANSCRIPT));
        assert_eq!(at(r.digest), ("Leaf.Hashes", Side::Hashes, LEAVES));
        assert_eq!(h.ids().filter(|&r| h.spec(r).bit_granular).collect::<Vec<_>>(), vec![r.positions], "PCS.Sel alone is claimed at bit granularity");
    }
}

#[cfg(test)]
mod app_tests {
    use super::*;
    use crate::keccak::region::fixtures::{DUPLEX_OPENING, duplex_commitment, duplex_events_with_cap};
    use crate::keccak::region::opening::{DUPLEX_LABEL, schedule};
    use morps_field::ZipEq;

    /// The duplex fixture's layout, keyed with a key and a state as a
    /// proof of a recursion is.
    fn duplex_layout() -> HashLayout {
        let c = duplex_commitment();
        let s = schedule(&c, &DUPLEX_OPENING, &duplex_events_with_cap(1 << c.dims.cap_depth));
        let item = morps_core::channel::public_item(&[0x5A; 32], &[], &[0x6B; 32]);
        HashLayout::of_query(&s.opening, s.events.iter().copied(), Keyed::new(DUPLEX_LABEL, &item), 1).expect("the fixture places")
    }

    /// An application class takes the first aligned gap, the classes before it
    /// keep their places, and its tiles are the cells the design names.
    #[test]
    fn an_application_class_fills_a_gap() {
        let h = duplex_layout();
        let hashes = 8;
        let a = h.clone().with_application(hashes).expect("an application class");
        let (before, after) = (&h.lay.classes, &a.lay.classes);
        for (x, y) in before.iter().zip_eq(&after[..before.len()]) {
            assert_eq!(x.base, y.base, "a class moved");
        }
        let c = &after[APPLICATION];
        assert_eq!((c.real, c.hashes, c.blocks, c.base % hashes), (hashes, hashes, 1, 0));
        let spans: Vec<(usize, usize)> = after.iter().map(|r| (r.base, r.base + r.blocks.next_power_of_two() * r.hashes)).collect();
        for (i, x) in spans.iter().enumerate() {
            assert!(spans.iter().skip(i + 1).all(|y| x.1 <= y.0 || y.1 <= x.0), "classes overlap");
        }
        let app = a.groups[0].reads.app.host().expect("the application's tiles");
        let pre = a.cells(app.preimages).expect("the tile");
        assert_eq!(pre.len(), hashes << APP_BIT_LG);
        assert_eq!(pre[(3 << APP_BIT_LG) + 5], ((c.base + 3) << STATE_VARS) + 5);
        let dig = a.cells(app.digests).expect("the tile");
        assert_eq!(dig[(2 << 8) + 255], ((c.base + 2) << STATE_VARS) + rate_bit_cell(31, 7));
        let st = a.cells(app.child_state).expect("the tile");
        let t = &after[TRANSCRIPT];
        let slot = a.groups[0].framing.start + morps_core::channel::KEY_ELEMS;
        assert_eq!(st[0], ((t.base + (slot / ELEM_SLOTS) * t.hashes) << STATE_VARS) + rate_bit_cell(ELEM_BYTES * (slot % ELEM_SLOTS), 0));
        // The rate's lanes: three rows of the grid and lane 15.
        assert_eq!(a.pieces(app.preimages).expect("pieces").len(), 4);
        assert_eq!(a.pieces(app.digests).expect("pieces").len(), 1);
        assert!(h.groups[0].reads.app == GroupApp::None, "no application, no tile");
    }

    /// At arity one a class past every gap lengthens the axis, and no class
    /// moves.
    #[test]
    fn an_application_class_past_every_gap_lengthens_the_axis_at_arity_one() {
        let h = duplex_layout();
        let a = h.clone().with_application(1 << h.lay.nu).expect("an application class");
        assert!(a.lay.nu > h.lay.nu, "the axis lengthens");
        assert!(h.lay.classes.iter().zip_eq(&a.lay.classes[..h.lay.classes.len()]).all(|(x, y)| x.base == y.base), "a class moved");
    }

    #[test]
    fn an_application_class_is_a_power_of_two_beside_a_state() {
        assert!(matches!(duplex_layout().with_application(3), Err(e) if e.contains("not a power of two")));
        let key_only = crate::keccak::region::fixtures::duplex_layout();
        assert!(matches!(key_only.with_application(4), Err(e) if e.starts_with("App.ChildState")), "a public item with no state has no App.ChildState");
    }

    /// **An application on the first of two groups**
    /// (`docs/business-logic.md` §5.4): one `App.ChildState` a group,
    /// the first the first part's and the second the second part's own,
    /// moved by its group's base; an application on the second is refused.
    #[test]
    fn an_application_on_the_first_of_two_groups() {
        let state = |h: &HashLayout| h.cells(h.groups[0].reads.app.child_state().expect("an application")).expect("the tile");
        let (first, second) = (duplex_layout().with_application(8).expect("an application class"), duplex_layout());
        let h = HashLayout::stacked(vec![first.clone(), second.clone()]).expect("two groups stack");
        let app = h.groups[0].reads.app.host().expect("the application's tiles");
        let later = h.groups[1].reads.app;
        assert!(matches!(later, GroupApp::State(_)), "one App.ChildState a group, the first group's application");
        assert_eq!(h.cells(app.child_state).expect("the tile"), state(&first));
        let moved: Vec<usize> =
            state(&second.clone().with_application(8).expect("an application class")).into_iter().map(|c| c + (h.lay.groups[1].base << STATE_VARS)).collect();
        assert_eq!(h.cells(later.child_state().expect("a state")).expect("the tile"), moved, "the second group's tile, at its base");
        assert!(matches!(HashLayout::stacked(vec![second, first]), Err(e) if e.contains("other than the first")));
    }
}
