//! Where the transcript's bytes land: the tape's Fiat–Shamir stream as
//! positions in a Keccak absorb chain.
//!
//! A recursive verifier proves its challenges are the ones Fiat–Shamir
//! forces with the Keccak statement pointed at the transcript, which
//! commits the permutation inputs `X_j = S_j ⊕ delta_j`. [`place`] computes
//! the [`Image`]: where each byte of `delta_j` comes from, fixed by the
//! schedule ([`Image::fixed`]) or a cell's ([`Image::values`]), and the
//! block each challenge is squeezed from ([`Image::squeezed`])
//! (`docs/hash-layout.md` §3.2; the framing is `docs/hash-function.md` §4).

use crate::trace::Event;
use crate::transcript::Keyed;
use morps_field::{ELEM_BYTES, ZipEq};
use morps_hash::{MESSAGE_RATE, RATE, SLOTS, SQUEEZE_RATE, WIDTH};

use crate::transcript::{FrameSink, Framing, LEN_BYTES, TAG_BYTES};

/// One byte of the transcript's rate: which state it belongs to, and where.
/// Block `j` is `S_j`, absorbed into and squeezed from alike; the committed
/// permutation input at block `j` is `S_j` XOR that block's delta.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Spot {
    /// The state this byte belongs to.
    pub block: u32,
    /// Byte offset inside the rate, `0..RATE`.
    pub byte: u16,
}

/// One byte of an element at a spot of the image: byte `index` of the
/// element in witness cell `cell`, absorbed at `spot` (a witness byte) or
/// squeezed from it (a challenge byte).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CellByte {
    /// Where it lands, or the state and offset it is read from.
    pub spot: Spot,
    /// The witness cell holding the element.
    pub cell: u32,
    /// Which of the element's sixteen little-endian bytes this is.
    pub index: u8,
}

/// The transcript's absorbed image: every byte of it, placed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Image {
    /// Per block, the bytes the relation fixes, XOR-accumulated. The length
    /// is the number of states the transcript passes through (one more than
    /// the permutations when the last state is never absorbed into).
    ///
    /// * bytes `[MESSAGE_RATE, RATE)`, lane 16, are framing: the slot tag map,
    ///   a variable-length item's tag and `u32` length, the continuation
    ///   marker, and the run's `0x06`/`0x80` (`docs/hash-function.md` §4);
    /// * bytes `[0, MESSAGE_RATE)`, the payload slots, are zero except the
    ///   label's and the verifier key's bytes (the opening the constructor
    ///   absorbs). A slot an item's elements fill is zero here and
    ///   listed in [`Image::values`]; a slot no item reached is zero in both, a
    ///   constant of the shape like the framing.
    pub fixed: Vec<[u8; RATE]>,
    /// Per block, whether it opens a chained call
    /// (`docs/hash-function.md` §3–§4): its state is the previous
    /// block's digest in the first [`SQUEEZE_RATE`] bytes and zero after,
    /// not the previous block's whole output.
    pub chained: Vec<bool>,
    /// Every witness byte of the stream, in absorb order.
    pub values: Vec<CellByte>,
    /// Every challenge byte, in squeeze order.
    pub squeezed: Vec<CellByte>,
}

impl Image {
    /// Permutations the transcript runs: one per state it leaves.
    pub fn perms(&self) -> usize {
        self.fixed.len().saturating_sub(1)
    }

    /// The byte count of the opaque-bytes item that opens `block`, read off
    /// its lane-16 header (`0x03` and a `u32` length, `docs/hash-function.md`
    /// §4 rule 3), or `None` when the block opens no such item. Block 0's is
    /// the label's (the transcript's opening). The run's close lands past the
    /// header, so nothing else reaches those five bytes.
    pub fn opaque_len(&self, block: usize) -> Option<usize> {
        let lane = &self.fixed.get(block)?[MESSAGE_RATE..];
        (lane[0] == TAG_BYTES).then(|| {
            let len: [u8; LEN_BYTES] = lane[1..=LEN_BYTES].try_into().expect("the length bytes");
            u32::from_le_bytes(len) as usize
        })
    }

    /// The public item the opening carries after its label (the key, and a
    /// recursive proof's parameters and state after it,
    /// `crate::transcript::Transcript::keyed`, `docs/hash-function.md` §4):
    /// the flat payload slot it begins at, the one after the label's last
    /// (slot `s` of block `b` is `8b + s`), and its byte count, read off block
    /// 0's lane 16. `None` for an unkeyed opening: its byte 133 is zero or the
    /// run's close, never a public item's length
    /// ([`crate::transcript::is_public_len`]).
    pub fn public_item(&self) -> Option<(usize, usize)> {
        let label = self.opaque_len(0)?;
        let count = self.fixed[0][MESSAGE_RATE + crate::transcript::PUBLIC_LEN_AT] as usize;
        crate::transcript::is_public_len(count).then(|| (label.div_ceil(ELEM_BYTES), count))
    }

    /// Where element `k` of the absorbed stream lands: the spot of its first
    /// byte (the byte a multiple of sixteen). `None` past the stream's end.
    pub fn element(&self, k: usize) -> Option<Spot> {
        self.values.get(k * ELEM_BYTES).map(|v| v.spot)
    }

    /// Where challenge `c` is read from: the spot of its first byte, rate byte
    /// `0` or `16` of one state ([`SQUEEZE_RATE`]). `None` past the last
    /// squeeze.
    pub fn challenge(&self, c: usize) -> Option<Spot> {
        self.squeezed.get(c * ELEM_BYTES).map(|s| s.spot)
    }

    /// Every block's delta given the witness: the fixed bytes with every value
    /// byte XORed in. Block `j`'s is `X_j + S_j`, the Keccak statement's
    /// message, here to be checked rather than committed.
    pub fn deltas(&self, z: &[crate::F128]) -> Vec<[u8; RATE]> {
        let mut out = self.fixed.clone();
        for v in &self.values {
            let b = z[v.cell as usize].to_le_bytes()[v.index as usize];
            out[v.spot.block as usize][v.spot.byte as usize] ^= b;
        }
        out
    }

    /// Each state as the chain and the dense layout read it ([`Block`]),
    /// one per [`Image::fixed`] entry, a function of the schedule alone. A
    /// block that opens a call fills its payload slots up to the last one an
    /// element fills; a chained block at least the accumulator's
    /// [`morps_hash::CHAIN_SLOTS`], block 0 the label's and the public
    /// item's ([`Image::opaque_len`], [`Image::public_item`]), whatever
    /// their bytes.
    pub fn blocks(&self) -> Vec<Block> {
        let slot = |byte: usize| byte / ELEM_BYTES + 1;
        let opening = self.opaque_len(0).map_or(0, |len| len.div_ceil(ELEM_BYTES));
        let public = self.public_item().map_or(0, |(start, len)| start + len.div_ceil(ELEM_BYTES));
        let mut out: Vec<Block> = self
            .chained
            .iter()
            .zip_eq(&self.fixed)
            .enumerate()
            .map(|(j, (&chained, fixed))| {
                let side = u64::from_le_bytes(fixed[MESSAGE_RATE..].try_into().expect("lane 16's eight bytes"));
                let input = match (j, chained) {
                    (0, _) => Input::Opens { slots: opening.max(public).min(SLOTS) },
                    (_, false) => Input::Continues,
                    (_, true) => Input::Opens { slots: morps_hash::CHAIN_SLOTS },
                };
                Block { input, side }
            })
            .collect();
        for v in &self.values {
            if let Input::Opens { slots } = &mut out[v.spot.block as usize].input {
                *slots = (*slots).max(slot(v.spot.byte as usize));
            }
        }
        out
    }
}

/// A transcript state as the chain sees it (`docs/hash-function.md`
/// §4): what its permutation input holds, and lane 16's framing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    /// The payload and capacity lanes.
    pub input: Input,
    /// Lane 16 of [`Image::fixed`]: the framing the schedule fixes, the
    /// block's lane-16 delta.
    pub side: u64,
}

/// A transcript block's input lanes besides lane 16.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Input {
    /// A block that opens a call (block 0, or one that opens a chained call,
    /// the accumulator in its first [`morps_hash::CHAIN_SLOTS`] slots):
    /// payload slots `slots..` are zero fill and lanes 17–24 zero.
    Opens {
        /// Payload slots up to the last filled one.
        slots: usize,
    },
    /// A block inside a wide call: its input continues the block before.
    Continues,
}

/// The transcript's position bookkeeping: the block framing
/// `morps_core::transcript::Transcript` runs ([`Framing`], one copy) over
/// [`Out`], the image in place of the sponge's state.
struct Cursor {
    framing: Framing,
    out: Out,
}

/// The sponge's side of a [`Cursor`], its state dropped: the image placed,
/// the permutations run, the squeeze position and whether an absorb run is
/// open. The sponge's absorb position is `MESSAGE_RATE + frame`, which is
/// why its close lands in lane 16.
struct Out {
    im: Image,
    perms: u32,
    squeeze_pos: usize,
    pending: bool,
}

impl Out {
    /// Room for the block now open, so a spot can always be written.
    fn room(&mut self) {
        while self.im.fixed.len() <= self.perms as usize {
            self.im.fixed.push([0u8; RATE]);
            self.im.chained.push(false);
        }
    }

    /// `Sponge::begin_call`: when the open state has been read, it becomes
    /// a chained call's first block, the accumulator's tag in its lane.
    fn begin_call(&mut self) {
        if self.squeeze_pos == RATE {
            return;
        }
        self.room();
        let j = self.perms as usize;
        self.im.chained[j] = true;
        self.im.fixed[j][MESSAGE_RATE] ^= morps_hash::TAG_CHAIN;
        self.squeeze_pos = RATE;
        self.pending = true;
    }

    /// `Sponge::close_pending`: the padded close's two bytes in lane 16,
    /// `0x06` at the first of its bytes the framing left unused (`frame` of
    /// them written, never all eight, `docs/hash-function.md` §4 rule 4)
    /// and `0x80` at the rate's last.
    fn close(&mut self, frame: usize) {
        self.room();
        let b = &mut self.im.fixed[self.perms as usize];
        b[MESSAGE_RATE + frame] ^= 0x06;
        b[RATE - 1] ^= 0x80;
        self.pending = false;
    }

    /// The open block, absorbed into: the run is open and the squeeze
    /// position spent (`Sponge::absorb_slot`, `Sponge::absorb_frame`).
    fn block(&mut self) -> &mut [u8; RATE] {
        self.begin_call();
        self.pending = true;
        self.squeeze_pos = RATE;
        self.room();
        &mut self.im.fixed[self.perms as usize]
    }
}

impl FrameSink for Out {
    fn next_block(&mut self) {
        self.begin_call();
        self.perms += 1;
        self.room();
    }
    fn next_step(&mut self, frame: usize) {
        self.close(frame);
        self.perms += 1;
        self.squeeze_pos = 0;
        self.begin_call();
    }
    fn frame(&mut self, off: usize, bytes: &[u8]) {
        let b = self.block();
        for (i, &c) in bytes.iter().enumerate() {
            b[MESSAGE_RATE + off + i] ^= c;
        }
    }
}

impl Cursor {
    fn new() -> Self {
        Self { framing: Framing::default(), out: Out { im: Image::default(), perms: 0, squeeze_pos: RATE, pending: false } }
    }

    /// `Transcript::fill_slot`: the next payload slot's first rate byte.
    fn fill_slot(&mut self) -> Spot {
        let k = self.framing.fill_slot(&mut self.out);
        self.out.block();
        Spot { block: self.out.perms, byte: (k * ELEM_BYTES) as u16 }
    }

    /// Absorb one element out of a witness cell into the next slot.
    fn slot_cell(&mut self, cell: u32) {
        let spot = self.fill_slot();
        for i in 0..ELEM_BYTES {
            self.out.im.values.push(CellByte { spot: Spot { block: spot.block, byte: spot.byte + i as u16 }, cell, index: i as u8 });
        }
    }

    /// Squeeze one challenge into `cell`: `Sponge::squeeze`, capped at the
    /// digest pair ([`SQUEEZE_RATE`]). A challenge is read from rate bytes
    /// `[0, 16)` or `[16, 32)` of one state. The third challenge of a run
    /// hashes the accumulator alone: the block it leaves opens a chained call
    /// closed at once (`Out::begin_call`, `Out::close`), its lane 16
    /// `TAG_CHAIN` and the close, and the challenge is read from the next
    /// state.
    fn squeeze(&mut self, cell: u32) {
        if self.out.pending {
            self.out.close(self.framing.frame);
        }
        self.framing = Framing::chained();
        if self.out.squeeze_pos >= SQUEEZE_RATE {
            if self.out.squeeze_pos == SQUEEZE_RATE {
                self.out.begin_call();
                self.out.close(self.framing.frame);
            }
            self.out.squeeze_pos = 0;
            self.out.perms += 1;
        }
        let o = &mut self.out;
        o.room();
        for i in 0..ELEM_BYTES {
            o.im.squeezed.push(CellByte { spot: Spot { block: o.perms, byte: (o.squeeze_pos + i) as u16 }, cell, index: i as u8 });
        }
        o.squeeze_pos += ELEM_BYTES;
    }
}

/// Field elements a run of events absorbs (each message's arity), in
/// [`Image::values`] order. The label and the key absorb none. So element
/// `elements(prefix) + k` of a placed stream is element `k` of what follows
/// the prefix.
pub fn elements(events: &[Event]) -> usize {
    events.iter().filter_map(Event::read).map(|(_, arity)| arity as usize).sum()
}

/// Challenges a run of events squeezes ([`Image::squeezed`]).
pub fn squeezes(events: &[Event]) -> usize {
    events.iter().filter(|e| matches!(e, Event::Squeeze)).count()
}

/// **Place every byte of the transcript `steps` drive**, every value and
/// challenge byte charged to cell zero.
///
/// `keyed` is the run's domain separator and the public item its
/// constructor absorbed after it ([`crate::transcript::Transcript::keyed`]).
/// [`Image::fixed`] and every [`Spot`] are exact, a function of the steps,
/// the label and the public item; only the `cell` fields are placeholders,
/// in absorb and squeeze order (element `k` is the `k`-th run of
/// [`ELEM_BYTES`] entries of [`Image::values`]), for a caller to renumber;
/// the values and challenges counted first, so each list is allocated once.
pub fn place(steps: impl IntoIterator<Item = Event, IntoIter: Clone>, keyed: Keyed<'_>) -> Image {
    let steps = steps.into_iter();
    let (mut elems, mut squeezes) = (0, 0);
    for e in steps.clone() {
        match e.read() {
            Some((_, arity)) => elems += arity as usize,
            None => squeezes += 1,
        }
    }
    let mut cur = Cursor::new();
    cur.out.im.values.reserve_exact(ELEM_BYTES * elems);
    cur.out.im.squeezed.reserve_exact(ELEM_BYTES * squeezes);

    // `Transcript::keyed`'s opening: one variable-length item whose bytes the
    // schedule fixes, the label then the key (and a state) in the slots after
    // it (`docs/hash-function.md` §4).
    cur.framing.open(keyed.label, keyed.public, &mut cur.out, |o, k, chunk| {
        let b = o.block();
        for (i, &c) in chunk.iter().enumerate() {
            b[k * ELEM_BYTES + i] ^= c;
        }
    });

    for ev in steps {
        match ev {
            Event::ReadMsg { tag, arity } | Event::ReadClear { tag, arity } => {
                // `absorb_tagged`: the kind tag in the slot tag map, then the elements.
                cur.framing.begin_item(tag, &mut cur.out);
                for _ in 0..arity {
                    cur.slot_cell(0);
                }
            }
            Event::Squeeze => cur.squeeze(0),
        }
    }
    cur.out.im
}

/// The transcript's states and the permutation inputs a statement commits:
/// the sponge run with only XOR, permute and the chain's reset, rebuilt
/// from where the tape's bytes land and what its cells hold. A transcript
/// class is built from these: the transcript is not a flat absorb (it
/// closes a call at every squeeze and every step, and a chained block's
/// state is the previous digest alone), so `morps_iop::keccak::sponge`'s
/// flat-payload derivation does not apply.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chain {
    /// `S_j`, the state block `j` is absorbed into and squeezed from.
    /// One longer than [`Chain::inputs`]: the last state is left.
    pub states: Vec<[u8; WIDTH]>,
    /// `X_j = S_j + delta_j`, the permutation input, and the only part
    /// of this a statement commits.
    pub inputs: Vec<[u8; WIDTH]>,
}

/// Run the chain a placement describes over a witness.
pub fn chain(im: &Image, z: &[crate::F128]) -> Chain {
    let deltas = im.deltas(z);
    let mut states = Vec::with_capacity(im.perms() + 1);
    let mut inputs = Vec::with_capacity(im.perms());
    let mut st = [0u8; WIDTH];
    for (j, d) in deltas.iter().take(im.perms()).enumerate() {
        if im.chained[j] {
            st[SQUEEZE_RATE..].fill(0);
        }
        states.push(st);
        for (b, &x) in st[..RATE].iter_mut().zip_eq(d.iter()) {
            *b ^= x;
        }
        inputs.push(st);
        morps_hash::permute(&mut st);
    }
    states.push(st);
    Chain { states, inputs }
}

#[cfg(test)]
mod duplex_cost {
    use super::*;
    use crate::trace::Event;

    /// A round is one permutation: one step on the accumulator, permute, read
    /// the challenge out (`docs/hash-function.md` §3). A run of
    /// challenges after one absorb reads that state's digest and no more
    /// ([`SQUEEZE_RATE`], `docs/hash-function.md` §4 rule 5), so `k` cost
    /// `⌈k/2⌉` permutations. The opening (the label and the key) owns its
    /// block (`docs/hash-function.md` §4), so the first round starts in block
    /// 1 and every count is one above the round count.
    #[test]
    fn a_round_is_one_permutation() {
        let msg = Event::ReadMsg { tag: 0x04, arity: 1 };
        let sq = Event::Squeeze;
        let n = |e: Vec<Event>| place(e, Keyed::new(b"label", &[0u8; 32])).perms();

        // One round: one permutation, over the opening's own block.
        assert_eq!(n(vec![msg, sq]), 2, "the opening's block, then absorb-permute-squeeze");
        // Ten rounds: ten, however little each one sends.
        assert_eq!(n((0..10).flat_map(|_| [msg, sq]).collect()), 11);
        // A run of challenges after one absorb reads the digest pair of
        // one state, then permutes for the next pair: ⌈k/2⌉ in all.
        let run = |k: usize| n(std::iter::once(msg).chain(std::iter::repeat_n(sq, k)).collect());
        assert_eq!(run(2), 2, "two challenges ride one permutation");
        assert_eq!(run(3), 3, "the third permutes");
        assert_eq!(run(8), 5, "eight challenges are four digests");
        assert_eq!(run(9), 6);
        // The framing is in lane 16 and the accumulator in a step's first two
        // slots, so a step holds six elements and the seventh chains into the
        // next (`docs/hash-function.md` §3–§4). The opening's call is
        // closed by the first step.
        assert_eq!(n(vec![Event::ReadMsg { tag: 0x04, arity: 6 }]), 1, "six elements fit");
        assert_eq!(n(vec![Event::ReadMsg { tag: 0x04, arity: 7 }]), 2, "the seventh chains");
        // Six one-element messages cost what one six-element message costs:
        // each spends a byte of the slot tag map, not a payload slot.
        assert_eq!(n(std::iter::repeat_n(msg, 6).collect()), 1);
        assert_eq!(n(std::iter::repeat_n(msg, 7).collect()), 2);
        assert_eq!(n(std::iter::repeat_n(msg, 12).collect()), 2);
        // A wide kind's run is one call: the opening's own when it follows
        // it, eight elements a block.
        let cap = |k: usize| n(std::iter::repeat_n(Event::ReadClear { tag: 0x33, arity: 2 }, k).collect());
        assert_eq!((cap(4), cap(5)), (1, 2), "four cap entries a block");
    }

    /// The image is the live transcript's own bytes: replay a tape with every
    /// kind of event, run its states, and read the challenges out; they are
    /// what a real [`crate::transcript::Transcript`] draws on the same
    /// schedule. Every element byte is charged to cell 0 (hence one repeated
    /// value on the live side): framing, block boundaries and squeeze positions
    /// are value-independent.
    #[test]
    fn the_image_replays_the_live_transcript() {
        use crate::transcript::Transcript;

        let v = crate::F128::from_u128(0x0f1e_2d3c_4b5a_6978_8796_a5b4_c3d2_e1f0);
        let events = vec![
            Event::ReadMsg { tag: 0x04, arity: 3 },
            Event::Squeeze,
            Event::ReadMsg { tag: 0x05, arity: 8 },
            Event::Squeeze,
            Event::Squeeze,
            Event::ReadClear { tag: 0x06, arity: 1 },
            Event::ReadMsg { tag: 0x04, arity: 3 },
            Event::Squeeze,
            Event::ReadMsg { tag: 0x07, arity: 2 },
            Event::Squeeze,
            // A run long enough to continue three times, then an absorb
            // onto a state read part-way (the run is odd).
            Event::Squeeze,
            Event::Squeeze,
            Event::Squeeze,
            Event::Squeeze,
            Event::Squeeze,
            Event::Squeeze,
            Event::ReadMsg { tag: 0x05, arity: 9 },
            Event::Squeeze,
            Event::Squeeze,
            Event::Squeeze,
        ];
        let label = b"a label of its own block";
        let key = [0xA5u8; 32];
        let im = place(events.clone(), Keyed::new(label, &key));
        let ch = chain(&im, &[v]);

        let mut t = Transcript::keyed(Keyed::new(label, &key));
        let mut want = Vec::new();
        for ev in &events {
            match *ev {
                Event::ReadMsg { tag, arity } | Event::ReadClear { tag, arity } => {
                    t.absorb_tagged(tag, &vec![v; arity as usize]);
                }
                Event::Squeeze => want.push(t.challenge()),
            }
        }

        assert_eq!(im.squeezed.len(), want.len() * ELEM_BYTES, "one spot per challenge byte");
        assert!(im.squeezed.iter().all(|s| (s.spot.byte as usize) < SQUEEZE_RATE), "every challenge byte is read from the digest pair");
        for (i, c) in want.iter().enumerate() {
            let bytes: Vec<u8> =
                im.squeezed[i * ELEM_BYTES..(i + 1) * ELEM_BYTES].iter().map(|s| ch.states[s.spot.block as usize][s.spot.byte as usize]).collect();
            let got = crate::F128::from_le_bytes(bytes.try_into().expect("sixteen bytes"));
            assert_eq!(got, *c, "challenge {i} is not where the image says it is");
        }
    }

    /// [`elements`] / [`squeezes`] of a prefix are where the elements and
    /// challenges after it start, on one duplex.
    #[test]
    fn a_tail_continues_the_same_duplex() {
        let head = vec![Event::ReadMsg { tag: 0x05, arity: 3 }, Event::Squeeze, Event::ReadMsg { tag: 0x04, arity: 2 }, Event::Squeeze];
        let tail = vec![
            Event::ReadClear { tag: 0x31, arity: 8 },
            Event::ReadClear { tag: 0x31, arity: 8 },
            Event::Squeeze,
            Event::Squeeze,
            Event::ReadClear { tag: 0x32, arity: 1 },
            Event::Squeeze,
            Event::Squeeze,
            Event::Squeeze,
        ];
        let (label, key) = (b"tail", [7u8; 32]);
        let with = place(head.iter().chain(&tail).copied(), Keyed::new(label, &key));
        assert_eq!((elements(&head), squeezes(&head)), (5, 2));
        assert_eq!((elements(&tail), squeezes(&tail)), (17, 5));
        // The tail's row is a wide run: its call opens on the state the
        // head's last squeeze read, the accumulator alone in that block, and
        // its first element is slot 0 of the next; its sixteen elements fill
        // two blocks.
        let (e0, c0) = (elements(&head), squeezes(&head));
        let first = with.element(e0).expect("the tail's first element");
        assert_eq!(first.byte, 0);
        let opened = with.challenge(c0 - 1).expect("the head's last").block;
        assert_eq!(first.block, opened + 1);
        assert!(with.chained[opened as usize] && !with.chained[first.block as usize]);
        for e in 0..16 {
            let s = with.element(e0 + e).expect("a row element");
            assert_eq!((s.block, s.byte as usize), (first.block + e as u32 / 8, 16 * (e % 8)));
        }
        // A run of three challenges reads a digest pair, then half of
        // the next state's.
        let q: Vec<Spot> = (2..5).map(|k| with.challenge(c0 + k).expect("a query")).collect();
        assert_eq!(q[1].block, q[0].block);
        assert_eq!(q[2].block, q[0].block + 1);
        assert_eq!(q.iter().map(|s| s.byte).collect::<Vec<_>>(), vec![0, 16, 0]);
        assert_eq!(with.element(elements(&head) + elements(&tail)), None);
    }

    /// Nothing but items in the payload slots: the fixed bytes are in lane 16,
    /// except the label's and the key's content.
    #[test]
    fn the_payload_carries_items_and_zero_fill_only() {
        let events = vec![
            Event::ReadMsg { tag: 0x04, arity: 3 },
            Event::Squeeze,
            Event::ReadMsg { tag: 0x05, arity: 5 },
            Event::Squeeze,
            // A run of five: two continuations, each an empty run
            // closed in lane 16 of the block it leaves.
            Event::Squeeze,
            Event::Squeeze,
            Event::Squeeze,
            Event::Squeeze,
            Event::ReadMsg { tag: 0x04, arity: 1 },
            Event::Squeeze,
        ];
        let (label, key) = (b"label", [0x5Au8; 32]);
        let im = place(events, Keyed::new(label, &key));
        // the opening 0, message 1, message 2, the run's pairs 3, 4, 5,
        // the message 5 (onto the half-read state) and its squeeze 6.
        let mut empty = [0u8; morps_hash::SIDE_BYTES];
        empty[0] = morps_hash::TAG_CHAIN;
        empty[1] = 0x06;
        empty[morps_hash::SIDE_BYTES - 1] = 0x80;
        for j in [3, 4] {
            assert_eq!(im.fixed[j][MESSAGE_RATE..], empty, "block {j} is the accumulator's alone, closed");
        }
        assert_eq!(im.perms(), 6, "a run of five is three permutations");

        for (j, b) in im.fixed.iter().enumerate() {
            let payload = &b[..MESSAGE_RATE];
            if j == 0 {
                // The opening's block: the label, its slot's zero fill, the
                // key from slot 1, then zero fill.
                assert_eq!(&payload[..label.len()], label);
                assert!(payload[label.len()..ELEM_BYTES].iter().all(|&x| x == 0), "the label's fill");
                assert_eq!(&payload[ELEM_BYTES..3 * ELEM_BYTES], &key);
                assert!(payload[3 * ELEM_BYTES..].iter().all(|&x| x == 0), "zero fill");
            } else {
                assert!(payload.iter().all(|&x| x == 0), "block {j} has a fixed byte in a payload slot");
            }
        }
        // The framing is in the lane: block 0 is the opening's header, `0x03`,
        // the label's length and the key's.
        assert_eq!(im.fixed[0][MESSAGE_RATE], TAG_BYTES);
        assert_eq!(&im.fixed[0][MESSAGE_RATE + 1..MESSAGE_RATE + 1 + LEN_BYTES], &(label.len() as u32).to_le_bytes());
        assert_eq!(im.fixed[0][MESSAGE_RATE + 1 + LEN_BYTES], 32);
        assert_eq!((im.opaque_len(0), im.public_item()), (Some(label.len()), Some((1, 32))), "the key at slot 1");
    }
}
