"""The transcript and the fresh-sponge hashes, with stock SHA3-256.

Ported from docs/hash-function.md (sections 3-5). The Keccak duplex exists
only in Rust: the transcript is a chain of SHA3-256 calls, each the
previous digest then a step or a long call's blocks, so this module
computes each call with hashlib and implements no permutation.
`Sponge`, `Framing` and `Transcript` mirror morps_hash::Sponge and
morps_core::transcript's Framing and Transcript method for method.
"""

import hashlib

from . import f128

RATE = 136

# A rate block: eight 16-byte payload slots and the eight-byte side
# channel of lane 16 (docs/hash-function.md sections 4 and 4.1).
MESSAGE_RATE = 128
SIDE_BYTES = RATE - MESSAGE_RATE
SLOT_BYTES = 16
SLOTS = MESSAGE_RATE // SLOT_BYTES

# Bytes a squeeze reads from one permutation: rate bytes [0, 32), the
# digest pair (morps_hash::SQUEEZE_RATE, docs/hash-function.md section 4
# rule 5). A run that needs more closes an empty run, so every 32
# squeezed bytes are a stock SHA3-256 digest.
SQUEEZE_RATE = 32
# A transcript's public item: the verifier key, then optionally at most
# MAX_PARAMS network parameters (16 bytes each) and the state (32 bytes)
# (morps_core::transcript::{MAX_PARAMS, public_bytes, is_public_len},
# docs/transcript.md section 2.1, docs/network-parameters.md section 2.2).
KEY_BYTES = 32
STATE_BYTES = 32
MAX_PARAMS = 3


def public_bytes(n_params):
    """The bytes of a public item with `n_params` parameter elements."""
    return KEY_BYTES + 16 * n_params + STATE_BYTES


def is_public_len(n):
    """Whether `n` is a public item's length: a key, or a key, at most
    MAX_PARAMS parameters and a state."""
    return n == KEY_BYTES or any(n == public_bytes(k) for k in range(MAX_PARAMS + 1))


# ------------------------------------------- the fresh-sponge hashes
#
# Merkle leaves, nodes, caps and the proof-of-work candidate are not
# transcripts: each opens a fresh sponge and absorbs one message, under
# the format of docs/hash-function.md section 4.1 (morps_hash::Framed).
# A block carries MESSAGE_RATE = 128 payload bytes and, in its last
# eight (lane 16, rate bytes [128, 136)), a side channel addressed by
# block:
#
#   * no header -- the payload starts at byte 0 of block 0;
#   * block 0's side lane is the domain byte at 128, zeros to 135;
#   * a single-block message is zero-filled to byte 128 and the tag
#     written there, so the tag's position is fixed and SHA3's own
#     0x06 lands at 129 by itself;
#   * the closing block's lane is the FIPS-202 padding;
#   * a hiding leaf's 16-byte salt rides the lanes of blocks B-3 and
#     B-2, which exist only at B >= 4 (block 0's lane is the tag and
#     the closing block's is the padding), so a salted message shorter
#     than 385 payload bytes is zero-extended to four blocks;
#   * every other lane is zero.
#
# The digest is then stock SHA3-256 of that byte string, which is what
# `fresh_hash` below computes with hashlib -- the executable form of
# the claim that the format is recomputable off the spec.

SALT_BYTES = 2 * SIDE_BYTES
MIN_SALTED_BLOCKS = 4

# morps_hash::domain.
MERKLE_LEAF = 0x10
MERKLE_NODE = 0x11
MERKLE_CAP = 0x12
# A family's key (morps_hash::domain::FAMILY, docs/family-key.md section 3).
FAMILY = 0x15
# 0x20 is reserved and never assigned: the grind is on the live
# transcript (docs/hash-function.md section 5.1, Transcript.grind below),
# so there is no fresh-sponge hash to separate.


def hash_permutations(payload_len: int) -> int:
    """Blocks such a hash costs; `payload_len` is the payload alone.

    Neither the tag nor a salt nor the padding is payload -- all three
    ride lane 16 -- so none of them ever buys a block.
    """
    return max(1, -(-payload_len // MESSAGE_RATE))


def salted_permutations(payload_len: int) -> int:
    """hash_permutations floored at MIN_SALTED_BLOCKS.

    A salted message needs two free side lanes, which exist only from
    four blocks up; below 385 payload bytes the message is zero-extended
    to reach them. Equal to hash_permutations at every deployed shape.
    """
    return max(MIN_SALTED_BLOCKS, hash_permutations(payload_len))


def framed(domain: int, payload: bytes, salt: bytes = b"") -> bytes:
    """The byte string morps_hash::Framed absorbs (morps_hash::framed).

    Per block: 128 payload bytes then that block's 8 side bytes, except
    the closing block, which contributes its payload tail alone and
    lets SHA3's finalize supply 0x06 and pad10*1 in its lane. A
    single-block message is zero-filled to 128 and ends with the tag.
    """
    if salt:
        assert len(salt) == SALT_BYTES, len(salt)
        blocks = salted_permutations(len(payload))
    else:
        blocks = hash_permutations(len(payload))
    out = bytearray()
    for b in range(blocks):
        out += payload[b * MESSAGE_RATE : (b + 1) * MESSAGE_RATE]
        if b + 1 == blocks:
            break
        # Zero-fill this block's payload region (only a zero-extended
        # salted message ever has one to fill) and write its side lane.
        out += bytes(b * RATE + MESSAGE_RATE - len(out))
        lane = bytearray(SIDE_BYTES)
        if b == 0:
            lane[0] = domain
        if salt:
            if b + 3 == blocks:
                lane[:] = salt[:SIDE_BYTES]
            elif b + 2 == blocks:
                lane[:] = salt[SIDE_BYTES:]
        out += lane
    if blocks == 1:
        out += bytes(MESSAGE_RATE - len(out))
        out.append(domain)
    return bytes(out)


def fresh_hash(domain: int, payload: bytes, salt: bytes = b"") -> bytes:
    """morps_hash::hash_leaf / hash_leaf_salted / hash_node / hash_cap."""
    return hashlib.sha3_256(framed(domain, payload, salt)).digest()


# Transcript item framing tags (morps_core::transcript).
ELEM_BYTES = 16

TAG_SCALAR = 0x01
TAG_SCALARS = 0x02
TAG_BYTES = 0x03

# Lane-16 byte 128 of a block CONTINUING a variable-length item: no item
# begins here. Outside every tag range, so a block's first lane byte
# says which kind of block it is. Framing only -- never an item's tag.
TAG_CONTINUE = 0x7F

# Bytes of the u32 little-endian length a variable-length item carries
# in lane 16 at bytes 129..133: elements for 0x02, bytes for 0x03.
LEN_BYTES = 4

# Lane-16 offset of a keyed opening's public-item byte count, byte 133
# (morps_core::transcript::PUBLIC_LEN_AT): the label's header, then this.
PUBLIC_LEN_AT = 1 + LEN_BYTES


def is_protocol_tag(tag: int) -> bool:
    """The protocol-message tag ranges, 0x04..=0x0F and 0x30..=0x3F.

    Mirrors morps_core::channel::Tag::is_protocol_tag (the Rust source
    of truth; the registry itself is the Tag enum there). The second
    range is reserved for the PCS opening's kinds; 0x10..=0x2F are the
    fresh-sponge domains and never appear inside a live transcript.
    """
    return 0x04 <= tag <= 0x0F or 0x30 <= tag <= 0x3F


# The head of lane 16 in a chained call's first block: its accumulator,
# a fixed-arity item in payload slots 0 and 1 (morps_hash::TAG_CHAIN,
# CHAIN_SLOTS; docs/hash-function.md sections 3-4).
TAG_CHAIN = 0x16
CHAIN_SLOTS = SQUEEZE_RATE // SLOT_BYTES


def wide(tag: int) -> bool:
    """morps_core::transcript::wide: a fixed-arity item whose run is one
    multi-block call, eight slots a block after the call's first -- the
    PCS's long clear runs (Cap, SHatHead, SHat, UBar;
    docs/hash-function.md sections 3-4)."""
    return tag in (0x30, 0x31, 0x33, 0x35)


def tag_entry(slot: int, tag: int):
    """morps_core::transcript::tag_entry: the slot tag map's entry for an
    item of tag `tag` beginning at `slot`, as (lane-16 offset, bytes):
    byte 128 + slot for slots 0-6; for slot 7 the tag's seven bits in the
    high bits of bytes 128..135, leaving byte 135 to the close."""
    assert tag < 0x80, tag
    if slot + 1 < SLOTS:
        return slot, bytes([tag])
    return 0, bytes(((tag >> j) & 1) << 7 for j in range(SIDE_BYTES - 1))


class Sponge:
    """morps_hash::Sponge as the transcript drives it, a chain of stock
    SHA3-256 calls (docs/hash-function.md sections 3-4), computed
    with hashlib: the Keccak state is not kept, only the open call's rate
    blocks and the last digest (rate bytes [0, 32) after a permutation).

    The fields are Rust's: `absorb_pos` where a close puts its 0x06,
    `squeeze_pos` the digest bytes read (RATE: the state is not read),
    `pending` an absorb since the last close. A permutation that closes a
    call is `_call`: SHA3-256 of the call's blocks, the last cut at
    `absorb_pos`, where SHA3's own padding supplies the close. The bytes
    past the cut are asserted zero, so the cut loses nothing.
    """

    def __init__(self):
        self.blocks = [bytearray(RATE)]
        self.absorb_pos = 0
        self.squeeze_pos = RATE
        self.pending = False
        self.out = bytes(SQUEEZE_RATE)

    def _call(self) -> None:
        """close_pending and the permutation after it: the call's digest."""
        assert self.pending, "a permutation of nothing absorbed is not a SHA3-256 call"
        assert self.absorb_pos < RATE, self.absorb_pos
        last = self.blocks[-1]
        assert not any(last[self.absorb_pos :]), "a byte past the close"
        msg = b"".join(bytes(b) for b in self.blocks[:-1]) + bytes(last[: self.absorb_pos])
        self.out = hashlib.sha3_256(msg).digest()
        self.pending = False

    def begin_call(self) -> None:
        """Sponge::begin_call: on a state that has been read, a fresh call
        whose first two payload slots hold the digest just read, the
        accumulator, under TAG_CHAIN at the head of lane 16. A no-op on a
        state not read: the first call, or a block inside one."""
        if self.squeeze_pos == RATE:
            return
        b = bytearray(RATE)
        b[:SQUEEZE_RATE] = self.out
        b[MESSAGE_RATE] = TAG_CHAIN
        self.blocks = [b]
        self.absorb_pos = MESSAGE_RATE + 1
        self.squeeze_pos = RATE
        self.pending = True

    def next_block(self) -> None:
        """Sponge::next_block: the call's next rate block, the absorb
        position at the head of lane 16."""
        self.begin_call()
        self.blocks.append(bytearray(RATE))
        self.absorb_pos = MESSAGE_RATE
        self.squeeze_pos = RATE

    def next_step(self) -> None:
        """Sponge::next_step: close the call and chain its digest into a
        new one."""
        self._call()
        self.squeeze_pos = 0
        self.begin_call()

    def absorb_slot(self, slot: int, item: bytes) -> None:
        assert slot < SLOTS and len(item) <= SLOT_BYTES, (slot, len(item))
        self.begin_call()
        self.pending = True
        self.squeeze_pos = RATE
        at = slot * SLOT_BYTES
        for i, c in enumerate(item):
            self.blocks[-1][at + i] ^= c

    def absorb_frame(self, off: int, data: bytes) -> None:
        assert off + len(data) <= SIDE_BYTES, (off, len(data))
        self.begin_call()
        at = MESSAGE_RATE + off
        assert self.absorb_pos <= at + len(data) or self.absorb_pos < MESSAGE_RATE, "lane 16 written out of order"
        self.pending = True
        self.squeeze_pos = RATE
        for i, c in enumerate(data):
            self.blocks[-1][at + i] ^= c
        self.absorb_pos = at + len(data)

    def squeeze(self, n: int) -> bytes:
        """Sponge::squeeze, capped at the digest pair: past a digest's two
        halves the next call is the accumulator alone."""
        out = bytearray()
        while len(out) < n:
            if self.squeeze_pos >= SQUEEZE_RATE:
                if self.squeeze_pos == SQUEEZE_RATE:
                    self.begin_call()
                self._call()
                self.squeeze_pos = 0
            k = min(n - len(out), SQUEEZE_RATE - self.squeeze_pos)
            out += self.out[self.squeeze_pos : self.squeeze_pos + k]
            self.squeeze_pos += k
        return bytes(out)


class Framing:
    """morps_core::transcript::Framing, the block framing over the sponge
    (docs/hash-function.md
    sections 3-4): `slot` walks the payload slots, `frame` lane 16;
    `blob` the open block is a variable-length item's, `wide` a wide
    item's (its blocks after the call's first hold eight slots and no
    accumulator)."""

    def __init__(self, slot=0, frame=0, blob=False, wide=False):
        self.slot, self.frame, self.blob, self.wide = slot, frame, blob, wide

    @classmethod
    def chained(cls):
        """A chained call's first block: the accumulator in its first
        slots, its tag the lane's first byte. After a squeeze, and after
        a step."""
        return cls(slot=CHAIN_SLOTS, frame=1)

    def _reset(self, other) -> None:
        self.slot, self.frame, self.blob, self.wide = other.slot, other.frame, other.blob, other.wide

    def next_block(self, s: Sponge) -> None:
        s.next_block()
        self._reset(Framing(wide=self.wide))

    def next_step(self, s: Sponge) -> None:
        s.next_step()
        self._reset(Framing.chained())

    def write(self, s: Sponge, off: int, data: bytes) -> None:
        s.absorb_frame(off, data)
        self.frame = off + len(data)

    def begin_item(self, tag: int, s: Sponge) -> None:
        """A fixed-arity item: its tag at the slot tag map's entry for the
        slot its first element fills. A wide item's first takes its own
        blocks after the call's first; any other item after a wide one, a
        variable-length one or a full block begins a step."""
        if wide(tag) and not self.wide:
            if not self.blob and (self.slot, self.frame) != (CHAIN_SLOTS, 1):
                self.next_step(s)
            self.wide = True
            self.next_block(s)
        elif wide(tag):
            if self.slot == SLOTS:
                self.next_block(s)
        elif self.blob or self.wide or self.slot == SLOTS:
            self.next_step(s)
        self.write(s, *tag_entry(self.slot, tag))

    def open_item(self, tag: int, length: int, s: Sponge) -> None:
        """A variable-length item: a fresh block of the call, tag and u32
        length in its lane, its payload slots owned by the item."""
        if self.blob or self.slot > 0 or self.frame > 0:
            self.next_block(s)
        self.write(s, 0, bytes([tag]) + length.to_bytes(LEN_BYTES, "little"))
        self.blob = True

    def fill_slot(self, s: Sponge) -> int:
        """The slot the next chunk fills: past a full block a
        variable-length item's continuation (TAG_CONTINUE), a wide item's
        next block, or else the next step."""
        if self.slot == SLOTS:
            if self.blob:
                self.next_block(s)
                self.write(s, 0, bytes([TAG_CONTINUE]))
                self.blob = True
            elif self.wide:
                self.next_block(s)
            else:
                self.next_step(s)
        self.slot += 1
        return self.slot - 1

    def open(self, label: bytes, public: bytes, s: Sponge) -> None:
        """Framing::open: the label's bytes header, the public item's byte
        count at PUBLIC_LEN_AT when there is one, the label sixteen bytes
        to a slot, then the public item from the next slot."""
        self.open_item(TAG_BYTES, len(label), s)
        if public:
            self.write(s, PUBLIC_LEN_AT, bytes([len(public)]))
        for data in (label, public):
            for i in range(0, len(data), SLOT_BYTES):
                s.absorb_slot(self.fill_slot(s), data[i : i + SLOT_BYTES])


class Transcript:
    """The live transcript, morps_core::transcript::Transcript: the
    framing over the chain of SHA3-256 calls (docs/hash-function.md
    sections 3-4). Every framing byte is
    in lane 16:

      * byte 128 + s is the tag of the item that begins at payload slot
        s, 0x00 where none does; slot 7's tag rides the high bits of
        bytes 128..135;
      * a call after the first opens with the previous digest, the
        accumulator, in slots 0 and 1 under TAG_CHAIN at byte 128;
      * a run is cut into steps of at most six item slots, each a call;
        a wide item's run (`wide`) is one call whose first block holds
        the accumulator alone, eight slots a block after it;
      * a variable-length item opens a fresh block of its call and owns
        every block it touches, tag at byte 128 and a u32 length at
        bytes 129..133; a continuation block carries TAG_CONTINUE;
      * a challenge is a half of the call's digest; past both halves the
        next call is the accumulator alone.
    """

    def __init__(self, label: bytes):
        self._fresh()
        self.framing.open(label, b"", self.sponge)

    @classmethod
    def keyed(cls, label: bytes, public: bytes):
        """Transcript::keyed: the opening -- the label, then the public
        item (the verifier key, or the key, the parameters and the state)
        in the slots after it, one bytes item whose header also carries the
        public item's byte count at lane-16 byte 133 -- and the item
        remembered, so a deciding run reads its inputs off it
        (interp.public_inputs). docs/hash-function.md section 4, the
        transcript's opening."""
        assert is_public_len(len(public)), "a public item is a key, or a key, at most three parameters and a state"
        t = cls.__new__(cls)
        t._fresh()
        t.framing.open(label, public, t.sponge)
        t.public = bytes(public) + bytes(public_bytes(0) - len(public)) if len(public) == KEY_BYTES else bytes(public)
        return t

    def _fresh(self) -> None:
        self.sponge = Sponge()
        self.framing = Framing()
        self.public = bytes(public_bytes(0))

    def key(self) -> bytes:
        """The verifier key this transcript was keyed with; all zero when
        none was."""
        return self.public[:KEY_BYTES]

    def params(self) -> bytes:
        """The network parameters this transcript was keyed with, between
        the key and the state, sixteen bytes each; empty when the public
        item was a key alone, or none was absorbed."""
        return self.public[KEY_BYTES:-STATE_BYTES]

    def state(self) -> bytes:
        """The state this transcript was keyed with, after the key and the
        parameters; zero when the public item was a key alone, or none was
        absorbed."""
        return self.public[-STATE_BYTES:]

    # ------------------------------------------------------- the items

    def _fill_slot(self, chunk: bytes) -> None:
        self.sponge.absorb_slot(self.framing.fill_slot(self.sponge), chunk)

    def absorb_bytes(self, data: bytes) -> None:
        self.framing.open_item(TAG_BYTES, len(data), self.sponge)
        for i in range(0, len(data), SLOT_BYTES):
            self._fill_slot(data[i : i + SLOT_BYTES])

    def absorb_scalar(self, v: int) -> None:
        self.framing.begin_item(TAG_SCALAR, self.sponge)
        self._fill_slot(f128.to_bytes(v))

    def absorb_slice(self, values) -> None:
        self.framing.open_item(TAG_SCALARS, len(values), self.sponge)
        for v in values:
            self._fill_slot(f128.to_bytes(v))

    def absorb_tagged(self, tag: int, values) -> None:
        assert is_protocol_tag(tag)
        assert values, "a fixed-arity item absorbs at least one element"
        self.framing.begin_item(tag, self.sponge)
        for v in values:
            self._fill_slot(f128.to_bytes(v))

    def squeeze_raw(self, n: int) -> bytes:
        """Transcript::squeeze_raw: `n` bytes, the framing then at a
        chained call's first block."""
        if n == 0:
            return b""
        out = self.sponge.squeeze(n)
        self.framing = Framing.chained()
        return out

    def challenge(self) -> int:
        return f128.from_bytes(self.squeeze_raw(16))

    def grind(self, tag: int, bits: int) -> int:
        """morps_core::transcript::Transcript::grind: the smallest nonce
        n such that absorbing the one-element message `tag || n` here and
        squeezing once gives a challenge whose lane 1 -- its high 64 bits
        -- has its low `bits` bits zero (docs/hash-function.md section
        5.1). 0 at bits == 0. A scan on copies; `self` is not touched."""
        import copy

        assert 0 <= bits <= 64, bits
        if bits == 0:
            return 0
        n = 0
        while True:
            t = copy.deepcopy(self)
            t.absorb_tagged(tag, [n])
            if grind_ok(t.challenge(), bits):
                return n
            n += 1


def grind_ok(c: int, bits: int) -> bool:
    """morps_core::transcript::grind_ok: the low `bits` bits of the
    challenge's lane 1 (bits [64, 64 + bits) of the 128-bit value) are
    zero. Lane 0's low bits are a query position, so the two are
    disjoint."""
    assert 0 <= bits <= 64, bits
    return (c >> 64) & ((1 << bits) - 1) == 0
