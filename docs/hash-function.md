# The MORPS hash function

**Status:** normative spec, the data layer (`morps-hash`) and the
transcript framing above it (`morps_core::transcript`); the code follows
it. Last checked against code 2026-11-22.

**One permutation, one construction, one domain-tag table — and the
digests are FIPS-202.** Everything in the stack that hashes — the
Fiat–Shamir transcript (its grind included, §5.1), the Merkle trees
(§4.2) and the prover's PRG (§5.2) — goes through `morps-hash`, so a recursive verifier arithmetizes
a *single* primitive; and every fresh-sponge digest, and every
challenge, is (half of) a genuine SHA3-256 output, so any stock library
reproduces it.

Implementation: `morps-hash/src/lib.rs` (the sponge, the fresh-sponge
format, the hashes), `morps-hash/src/merkle.rs` (trees and caps),
`morps-hash/src/prg.rs` (the prover's seed and its streams),
`morps-core/src/transcript.rs` (the live transcript's framing). Where
each hash of a recursion level lives in the committed witness is
`docs/hash-layout.md`.

## 1. Who calls the permutation

`morps_hash::permute_lanes` is the one implementation of Keccak-f[1600]
the hashing code (sponge, transcript, Merkle trees, grind, the prover's
PRG) calls, and the
only one `perm_count` counts. Two other call sites are not hashing:

- `morps_iop::keccak::{keccak_f, round}` is a portable reference
  implementation of the same permutation used by the prover's witness
  generation — the sponge's witness states and the chain's per-round
  states (`sponge`, `witness`, `chain`), the `Y` table
  (`witness::Permuted`, built once by `region::tables::HashTables::new`
  and stepped from by the chain). It recomputes values the hashing code already computed, and
  is not counted.
- `Sponge::shaping()` runs the same sponge over `shape_mix`, a
  SplitMix64 bijection on the lanes in place of Keccak-f: not a hash and
  not counted, for walks whose outcome depends only on the transcript's
  shape (`Transcript::shaping`; the driver's shaping walks in `morps-snark`). Its
  challenges are generic values, not Fiat–Shamir ones.

## 2. The permutation

Keccak-f[1600], 24 rounds, via `keccak::f1600` with the crate's `asm`
feature: on aarch64 with `FEAT_SHA3` it runs a hand-written ARMv8.2
sequence (`eor3`/`rax1`/`xar`/`bcax`), selected at **runtime** by a
`cpufeatures` probe, and falls back to the portable implementation
elsewhere.

The sponge state is stored **as `[u64; 25]` lanes**, never as bytes;
byte-level absorb and squeeze view the lane array directly
(`Sponge::bytes`, little-endian targets only, enforced by a
`compile_error!`).

## 3. The sponge

Keccak-f[1600] with SHA3-256's parameters and **XOR absorb**:

- **state** 200 bytes = 25 little-endian lanes;
- **rate** bytes `[0, 136)` = 1088 bits (`RATE`);
- **capacity** bytes `[136, 200)` = 512 bits, *never touched by input*;
- `absorb` **XORs** into rate positions, permuting when the rate
  fills; a nonempty absorb opens a *pending message*;
- the **close** of a pending message is FIPS-202's: the `0x06` suffix
  at the absorb position and `pad10*1`'s `0x80` at byte 135;
- `finalize_sha3` is the one-shot form: close, permute, read 32 bytes
  — on a fresh sponge, `absorb` + `finalize_sha3` IS SHA3-256;
- `squeeze` closes the pending message, permutes and reads the
  **digest**, rate bytes `[0, 32)` (`SQUEEZE_RATE`), two 16-byte
  challenges, and never bytes `32..136` (§4 rule 5); `ratchet` zeroes the
  rate and permutes (one-way).

**The chain.** The Fiat–Shamir transcript keeps no state across a read
but the digest it read. After a state has been read from, the next write
into it **begins a new call** (`Sponge::begin_call`): bytes `[32, 200)`
are zeroed, so the state is a fresh sponge holding the digest just read
in payload slots 0–1 — the **accumulator** — with its tag `TAG_CHAIN =
0x16` at byte 128. Every call is closed by FIPS-202's padding and
permuted before its digest is read, so every call is one SHA3-256 evaluation and the
transcript is a chain of them:

$$ h_0 = \mathrm{SHA3\text{-}256}(\mathrm{call}_0), \qquad h_i = \mathrm{SHA3\text{-}256}(\mathrm{call}_i), \quad \mathrm{call}_i \text{ beginning with } h_{i-1} $$

`call_0` is the opening (§4) and has no accumulator; §4 gives every
call's exact string. `next_step` ends a call inside an absorb run (close,
permute, begin the next call on the digest), which is how a run longer
than one block's slots is cut (§4). The construction is Chiesa and
Yogev's hash-chain Fiat–Shamir transformation.
Pinned by `padded_duplex_challenges_are_sha3` (the raw sponge) and the
transcript's own tests (§4).

**The state machine, exactly** — enough to reimplement the sponge with
no reference to the code. The state is 200 bytes plus an absorb position
`ap`, a squeeze position `sp`, and a pending flag; a fresh sponge is
all-zero with `ap = 0`, `sp = RATE`, pending clear. Write `D = 32`
(`SQUEEZE_RATE`, the digest) and `M = 128` (`MESSAGE_RATE`). `sp` takes
the values `0..=D` while a state is being read and the sentinel `RATE`
when it has not been read from.

- **begin a call**, before every write (`absorb`, `absorb_slot`,
  `absorb_frame`, `next_block`): if `sp ≠ RATE`, zero bytes `[D, 200)`,
  set byte `M` to `0x16`, set `ap = M + 1`, `sp = RATE` and pending.
  Otherwise nothing.
- **close**: if `ap = RATE`, permute and set `ap = 0`; XOR `0x06` at
  byte `ap` and `0x80` at byte `RATE − 1`; clear pending.
- `absorb(data)`, data nonempty: begin a call; set pending and
  `sp = RATE`. Then repeatedly: if `ap = RATE`, permute and set `ap = 0`;
  else XOR the next `min(remaining, RATE − ap)` bytes into the state at
  `ap` and advance `ap`. Empty input is a no-op.
- the transcript's block writes: `absorb_slot(s, item)` XORs `item` into
  payload slot `s` (`ap` unmoved); `absorb_frame(off, bytes)` XORs into
  bytes `M + off …` and sets `ap` just past them; both set pending and
  `sp = RATE`. `next_block` permutes and sets `ap = M`, `sp = RATE`: the
  call's next block. `next_step` closes, permutes, sets `sp = 0` and
  begins a call: the next call.
- `squeeze(n)`, n > 0: if pending, close. Set `ap = 0`, and repeatedly:
  if `sp = D` — the digest has been read through — begin a call and
  close it, **the accumulator alone**; then, if `sp ≥ D`, set `sp = 0`
  and permute; copy `min(remaining, D − sp)` bytes from the state at `sp`
  and advance `sp`.
- `ratchet`: set `ap = sp = RATE`, clear pending, zero bytes
  `[0, RATE)`, permute.
- `finalize_sha3` (the fresh-sponge one-shot): close as `squeeze` does,
  permute, read bytes `[0, D)`, and leave `sp = D`.

512 bits of capacity gives 256-bit collision resistance, matching the
256-bit digest. Each call, as each fresh-sponge hash, is modelled as a
random oracle through the sponge's indifferentiability
(Bertoni–Daemen–Peeters–Van Assche).

**Why XOR absorb costs the circuit nothing: message extraction.** The
proof system commits the **permutation inputs** — they are the Keccak
GKR's witness already — and each absorbed message is *extracted* from
data the proof carries anyway. Inside one call (a fresh-sponge hash's
blocks after its first, a transcript call's blocks after its first):

```
in_{t+1} = (rate(out_t) ⊕ msg_{t+1}) ‖ cap(out_t)      (SHA3 absorb)

⟺   msg_{t+1} = rate(in_{t+1}) ⊕ rate(out_t)           (extraction)
     cap(in_{t+1}) = cap(out_t)                          (linkage)
```

Both operands exist: `in_{t+1}` is committed, and `out_t = f(in_t)` is
what the Keccak chain proves. A block that opens a call — block 0 of a
fresh-sponge hash, and every transcript block that opens a call — has
the message as its whole input. So the outputs' table is a linear image
of the inputs' on the blocks that continue a call: `Preimages = X ⊕
Shift(Y)` with the shift on those blocks alone (`docs/hash-layout.md`
§6), and the capacity of every absorbed block pinned by a fixed-bytes
claim. A chained call's accumulator, lanes 0–3 of its first block, is
the previous call's digest; a parent states that as a claim pair, not
through the shift (`docs/hash-layout.md` §6, §7). Nothing about the
extraction constrains this crate beyond XOR absorb and `pad10*1` being
exactly FIPS-202's.

## 4. Framing: padding for hashes, lane 16 for the transcript

Two regimes; the second carries both obligations:

**Fresh-sponge hashes** are framed by §4.1's domain tag and by
`pad10*1` — padding is injective above one block, so no length prefix
is absorbed and none is needed (§4.1 states the single-block exception
and why it is safe here). Writing `framed(t, p, s)` for §4.1's absorbed
byte string under tag `t`, payload `p` and optional salt `s`:

| wrapper | digest |
| --- | --- |
| `hash_leaf(data)` | `SHA3-256(framed(0x10, data, —))` |
| `hash_leaf_salted(salt, data)` | `SHA3-256(framed(0x10, data, salt))` |
| `hash_node(l, r)` | `SHA3-256(framed(0x11, l ‖ r, —))` |
| `hash_cap(cap)` | `SHA3-256(framed(0x12, entries, —))` |
| `sha3_256(data)` | `SHA3-256(data)` — the raw compatibility entry, **not** framed |

**The live transcript** interleaves absorbs and squeezes, and it does
two things at once, both normative. *Framing:* `morps_core::transcript`
gives every absorbed item a tag and every item whose tag does not fix
its width a length, because padding cannot separate the items inside
one call and without the framing a prover could re-partition its
messages into a different transcript with the same challenges.
*Chaining:* the transcript is a chain of SHA3-256 calls (§3), each
closed by FIPS-202's padding before its digest is read — framing *and*
padding, not framing in place of it.

**Every framing byte lives in lane 16.** A rate block splits, as §4.1's
does, into `MESSAGE_RATE = 128` **payload** bytes — eight 16-byte
**slots**, lanes 0–15 — and the eight-byte **side channel** of lane 16,
rate bytes `[128, 136)`.

**The calls.** The framing (`morps_core::transcript::Framing`) decides
where a call ends:

- **The opening** is the first call and has no accumulator (below).
- **Every later call opens with the accumulator**, the previous call's
  32-byte digest, in slots 0–1 of its first block, its tag `TAG_CHAIN =
  0x16` at byte 128 (rule 2's entry for slot 0): a two-slot item the
  framing writes, never a message.
- **A step** is a one-block call: the accumulator and at most six slots
  of items, slots 2–7. A run of items longer than a step is cut
  (`next_step`): the step closes, its digest is the next step's
  accumulator, and an item may run from one step into the next, whose
  tag map says `0x00` at slot 2 where it continues. A sumcheck round is
  one step.
- **A wide call** holds a run of the wide kinds — `Cap`, `SHatHead`,
  `SHat`, `UBar` (`0x33`, `0x35`, `0x30`, `0x31`; `transcript::wide`) —
  as one multi-block call: the accumulator alone in its first block,
  then the items from slot 0 of the next, eight slots a block. A wide run
  directly after the opening continues the opening's call instead, with
  no accumulator (a level's cap). The next short item ends the call, as a
  squeeze does.
- **An empty call** is the accumulator alone: a squeeze run past a
  digest (rule 5).

**Rule 1 — a payload slot carries an absorbed item's bytes or zero
fill, and nothing else.** No tag, no length, no separator, no padding
byte ever lands in `[0, 128)`. Every item begins at a slot boundary, so
every field element covers two whole lanes. The accumulator is an item.

**Rule 2 — byte `128 + s` is the tag of the item that begins at slot
`s`**, and `0x00` when no item begins there — a continuation slot of an
item that began earlier, or a slot nothing reached. The lane-16 bytes
are a **slot tag map**, one entry per slot. Slot 7's entry has no byte
of its own: every tag is below `0x80`, so the seven bits of the tag of
an item beginning at slot 7 ride the free high bits of bytes `128..135`
— bit `j` of the tag at bit 7 of byte `128 + j` — and byte 135 stays the
close's (rule 4). A fixed-arity item
(`0x01`, the accumulator `0x16`, and the protocol kinds `0x04..=0x0F ∪
0x30..=0x3F`) tags its first slot only: its arity is a function of its
tag, so its extent needs no byte of its own.

**Rule 3 — a variable-length item opens a block and owns every block it
touches.** `0x02` (a field-element slice) and `0x03` (opaque bytes)
cannot be sized by their tag, so they carry a `u32` little-endian
length, and a length does not fit beside a full tag map. Such an item
begins at slot 0 of a fresh block of the call it is in; lane 16 of that
block is its tag at byte 128 and its length at bytes `129..133` — the
**element** count for `0x02`, the **byte** count for `0x03` — with
`133..136` zero, but for a keyed opening's byte 133 (the transcript's
opening, below). Each further block it needs carries the continuation
marker `0x7F` (`TAG_CONTINUE`) at byte 128 and zeros to 135. The item's
last block is not shared: a short item after it opens a new call, a
wide one the call's next block,
and the slots after the item's own are zero fill. On a level's
transcript the opening is the only variable-length item.

**Rule 4 — a call's close is `0x06` at the first lane-16 byte its last
block's framing did not use, and `0x80` at byte 135.** Those are the
sponge's own two bytes: the absorb position sits in lane 16 while a
block fills — at `128 + f`, where `f` is the count of lane-16 bytes
written into the open block — so the padding lands there without the
sponge knowing anything about framing. `f` is `s + 1` for a block whose
last item began at slot `s < 7`, `7` for a block in which an item began
at slot 7 (its tag is in bytes `128..135`, rule 2), `1` for a block
holding the accumulator alone, `5` for a variable-length item's first
block, `6` for a keyed transcript's opening (below), `1` for a
continuation, and `0` for a block of a wide call in which no item began.
So `f ≤ 7`, and a call always closes in its last block: at `f = 7` the
marker and `0x80` share byte 135 as `0x86`, stock SHA3-256's padding of
a message one byte short of the block.

**Rule 5 — a squeeze reads the digest, and no more.** A squeeze run
reads rate bytes `[0, 32)` of the state after the call's close and
permutation — lanes 0–3, one `SHA3-256` digest, two 16-byte challenges
— and **never bytes `32..136`**. When a run needs more, the transcript
makes an **empty call**: the accumulator alone, `0x16` at byte 128, the
close's `0x06` at 129 and `0x80` at 135 — permutes, and reads `[0, 32)`
of its digest. So:

- a run of `k` challenges costs `⌈k/2⌉` calls, and challenge `j` of a
  run is half `j mod 2` of digest `⌊j/2⌋`, every digest after the first
  the hash of the one before it alone;
- a challenge lies wholly inside lanes 0–1 or lanes 2–3 of one state:
  it never straddles lane 16 or a block boundary;
- the next absorb after a run begins a call on the digest last read,
  whether the run read one half of it or both: the whole digest is the
  accumulator.

The cap is a property of `morps_hash::Sponge::squeeze` for every
caller: the fresh-sponge hashes read exactly one digest through
`finalize_sha3`, and no caller reads the sponge as an XOF. A single call
asking for more than 32 bytes is the same run as the 16-byte calls it
covers.

The encodings, normative (field elements are their 16-byte
little-endian `u128` form throughout; `s` is the slot an item begins at
and `B` the block it begins in):

| item | payload | lane 16 |
| --- | --- | --- |
| the opening, unkeyed (at `new`) | the label as opaque bytes, from slot 0 of block 0 | `0x03` at 128, the label's `u32` byte count at `129..133` |
| the opening, keyed (at `keyed`) | the label from slot 0 of block 0, then the public item from slot `⌈len/16⌉` | as unkeyed, and the public item's byte count (`0x20`, or `0x40 + 0x10 n_π`) at 133; `0x7F` continuations |
| the accumulator | the previous call's digest, slots 0–1 of a call's first block | `0x16` at 128 |
| one field element | the element, in slot `s` | `0x01` at `128 + s` of `B` (at `s = 7`, in the high bits of `128..135`, rule 2) |
| field-element slice | one element to a slot, from slot 0 of a fresh `B` | `0x02` at 128, `u32` element count at `129..133`; `0x7F` at 128 of each continuation block |
| opaque bytes | the bytes, sixteen to a slot, from slot 0 of a fresh `B` | `0x03` at 128, `u32` byte count at `129..133`; `0x7F` continuations |
| protocol message | its `arity` elements in consecutive slots from `s` | `TAG` at `128 + s` of `B` (at `s = 7`, in the high bits of `128..135`) — no length, the tag fixes the arity |
| the call's close | — | `0x06` at `128 + f`, `0x80` at 135 |

**The transcript's opening.** A standalone transcript starts from the
all-zero state with one variable-length item, its **opening**, which
owns its blocks under rule 3. `Transcript::new(label)`'s opening is the
label as an opaque-bytes item. `Transcript::keyed(label, public)`'s
carries the **public item** in the same item: the verifier key (32
bytes, the artifact's hash, `docs/verifier-artifact-format.md` §8), or
the key, `n_π ≤ 3` network parameters of 16 bytes and a recursive
proof's 32-byte state ($$ 64 + 16\, n_\pi $$ bytes,
`morps_core::transcript::public_bytes`, `morps_core::channel::public_item`,
`docs/network-parameters.md` §2.2); every call site passes `n_π = 0`.
Lane 16 of block 0 is `0x03`, the label's `u32` byte count at
`129..133`, and the public item's byte count at 133 (`f = 6`); the
payload is the label from slot 0, zero fill to its last slot's end, and
the public item from the next slot, `⌈len/16⌉` — so the key's elements
cover whole lanes like any element's (rule 1). A label and an item that
fill at most eight slots (a label of 64 bytes beside a key and a state,
96 beside a key) leave the opening one
block; a longer one continues into `0x7F` blocks, the public item
running on where the label stops. The opening is the only item with a
byte at 133 and is always the transcript's first, so a block-0 header is
read with it and a later `0x03` header without it.
The block framing, the opening among it, is stated once in Rust
(`morps_core::transcript::Framing`), which `Transcript` runs over its
sponge and `absorb` over the image it places. Every challenge then
depends on the whole verifier. A protocol embedded in a larger one
continues the parent's sponge (`Transcript::from_state`) and hands it
back ratcheted (`into_state`), with no opening.

**Injectivity — why no re-partitioning of the same payload bytes
produces the same framing.** Read a call's blocks in order: lane 16 of
each one says, byte by byte, at which slots items begin and with which
tags (the low seven bits of byte `128 + s` for slot `s < 7`, the high
bits of bytes `128..135` for slot 7: disjoint bits, since every tag is
below `0x80`, and read only in a block whose byte 128 is not `0x02`,
`0x03` or `0x7F`, the blocks a variable-length item owns, in which no
item begins at slot 7), a variable-length item's tag carries its exact
length and a continuation marker says no item begins in that block at
all, and the close marker's position `128 + f` says which block ends the
call and after which framing byte. A call after the first opens with the
accumulator's `0x16`; the opening, the only call without it, is the
first. The opening adds one byte: block 0's byte 133 is the public
item's byte count, `0x20` or `0x40 + 0x10 n_π` (`0x40` to `0x70`), or
else `0x00` or the call's close `0x06` (an unkeyed opening) — values that
never coincide — so
`(len(label), len(public))` is read off block 0's lane 16, the label is
the first `len(label)` payload bytes and the public item the
`len(public)` bytes from slot `⌈len(label)/16⌉`, its key the first 32,
its state the last 32 and its parameters the rest. Two openings that
differ in their labels, in their public items or in where one ends and
the other begins differ in those lane-16 bytes or in the payload: a
label that is a prefix of another differs in its length, a label that
is another's label and key joined differs in its length and in byte 133,
and an unkeyed transcript under `label ‖ key` differs in byte 133. So the
partition of a call's payload bytes into items — every boundary and
every length, including the trailing zeros a slot's fill would otherwise
hide — is a function of the lane-16 bytes and the schedule alone, and
the decoding is the encoder's inverse. Hence two different item
sequences differ in their absorbed bytes, which is the property the
framing exists for; `absorption_is_unambiguous`,
`a_variable_length_item_carries_its_length`,
`a_keyed_opening_is_unambiguous` and
`a_keyed_opening_carries_parameters` (`morps-core/src/transcript.rs`)
are the tests.

**Every call is stock `SHA3-256` of its string**, as §4.1's hashes are.
Let a call's blocks be `B_0 … B_{k-1}` with `B_{k-1}` the one it closes
in, and `f` the close marker's offset in that block. The call's
**string** is

```
string(call) = B_0 ‖ … ‖ B_{k-2} ‖ B_{k-1}[0 .. 128+f]
```

— every byte of every earlier block, then the closing block up to but
not including the close marker's own position, which is precisely where
SHA3-256's `pad10*1` puts its `0x06` and, at byte 135, its `0x80`. Then
the digest of call `i` is `SHA3-256(string(call_i))`, its halves are the
challenges a squeeze reads from it, and for `i ≥ 1` its string begins
with `h_{i−1}`. An empty call's string is `h ‖ 0^96 ‖ 0x16`, 129 bytes.
A one-call transcript's first squeeze is literally
`SHA3-256(string(opening))`; an artifact's hash, the verifier key under
the label `morps-artifact-hash` (`docs/verifier-artifact-format.md` §8),
is one: the opening and the artifact's bytes as one opaque-bytes item.
Pinned against a second, hand-built implementation of the calls over
the `sha3` crate by `a_single_run_is_sha3_of_its_framing`,
`a_long_run_reads_digest_pairs`, `a_keyed_opening_is_one_item` and
`every_call_is_sha3_of_its_string` (`morps-core/src/transcript.rs`), and
by `padded_duplex_challenges_are_sha3` (`morps-hash`, the raw sponge
underneath, runs of 1, 2, 3 and 7 challenges). `python/morpsa/sponge.py`
is the second implementation of §3–§4: it replays the framing and
computes each call with `hashlib`, implementing no permutation, and
`python/morpsa/test_kats.py` holds it to the Rust transcript and grind
KATs.

**What the rule buys the recursion.** A consumer's claim is over a flat
item index, and with the framing out of the payload a wide call's item
`c` is at `(c ≫ 3, c mod 8)` on its blocks after its first, while a
step's items sit in slots 2–7, which the SC consumer reads over every
slot of every block (`SC.Messages`). Lane 16 is a public constant of the
schedule, pinned by the same fixed-bytes claims that pin the capacity
(`docs/hash-layout.md` §6, `morps_iop::keccak::region::fixed`).

### 4.1 The fresh-sponge message format — normative

**Every fresh-sponge hash** — `hash_leaf`, `hash_leaf_salted` and the
streaming `merkle::LeafHasher`, `hash_node`, `hash_cap` — absorbs its
message under the rules below, implemented once in `morps_hash::Framed`
and nowhere else. `sha3_256` is exempt: it is the raw compatibility
entry and takes none of them. **The transcript is exempt too** — it is a
chain of calls framed by §4, not a fresh-sponge hash. It splits a block the same way, 128
payload bytes and lane 16, but what its lane carries is its own framing
rather than a domain tag and a salt, and the rules for it are §4's.

A 136-byte rate block splits into

$$ \texttt{MESSAGE\_RATE} = 128 $$

**payload** bytes in lanes 0–15 and an eight-byte **side channel** in
lane 16 (rate bytes `[128, 136)`, `SIDE_BYTES`). The side channel is
addressed **by block**, and what sits in each block's lane is fixed by
that block's position:

**Rule 1 — the payload starts at byte 0 of block 0, and there is no
header.** Node: `left ‖ right`. Leaf: the symbols alone. Cap: the
entries. Payload byte `i` lands at rate byte `i mod 128` of block
`⌊i/128⌋` — so item `c` of a fixed-width item stream is at
`(c ≫ k, c mod 2^k)` for the item's own `k`, a bit split from the very
first item.

**Rule 2 — block 0's side lane is the domain tag.** The domain byte of
§5 at rate byte 128, zeros to 135. A hash whose payload fits in one
block is **zero-filled to byte 128** so the tag's position does not
depend on the payload's length; the tag is then the message's last
byte, so FIPS-202's `0x06` lands at byte 129 by itself and the hash is
still one permutation.

**Rule 3 — the closing block's side lane is the padding.** `0x06` after
the last message byte — byte 128 when the payload fills the block, byte
129 on a single-block hash where the tag is last — and `pad10*1`'s
`0x80` at byte 135. Both are applied by `Sponge::finalize_sha3`, not by
the format.

**Rule 4 — a hiding Merkle leaf's 16-byte salt rides the END of the
side channel.** Eight bytes in the lane of block `B−3` and eight in the
lane of block `B−2`, where `B` is the leaf's block count; the closing
block `B−1` keeps its padding and block 0 keeps its tag. The salt is
**not payload**: it does not move a symbol and it does not lengthen the
message. Plain leaves have no salt, and no other hash has one.

**Rule 5 — every other side lane is zero.**

**The absorbed string is stock `SHA3-256` material.** Per block: its
128 payload bytes, then its eight side-channel bytes — and for the
closing block, the payload tail alone, with `finalize_sha3` supplying
the padding in its lane. `morps_hash::framed(tag, payload, salt)` builds
that string, so the whole format is reproducible with a one-shot SHA3
API and no duplex — `python/morpsa/sponge.py`'s `framed`/`fresh_hash`
are exactly that, pinned cross-language by
`test_fresh_sponge_hash_format`, and `fresh_sponge_hashes_are_fips202`
pins it against the stock `sha3` crate on the Rust side.

**Block count.** A hash of `payload_len` **payload** bytes costs

$$ \max\left(1, \left\lceil \frac{\texttt{payload\_len}}{128} \right\rceil\right) $$

permutations (`morps_hash::hash_permutations`). **Nothing outside the
payload buys a block**: the tag, the padding and the salt all live in
lane 16, which no payload byte reaches. A payload that is an exact
multiple of 128 stays that many blocks, and a hiding leaf costs exactly
what the plain leaf of the same symbols costs.
`morps_iop::keccak::sponge::HashClass::payload_len` is the same convention,
carrying the class's `tag` beside it; `sponge_inputs_agree_with_the_hashers`
pins the class's block count, the hashers' and `hash_permutations`
against one another.

**The one place a salt is not free.** Block 0's lane is the tag and the
closing block's is the padding, so the salt's two halves need two lanes
strictly between them, which exist only from four blocks up. A salted
message shorter than `3·128 + 1 = 385` payload bytes is therefore
**zero-extended to four blocks** (`morps_hash::MIN_SALTED_BLOCKS`,
`salted_permutations`) rather than refused.

**One consequence worth stating, because it is a real loss.** Rule 2's
zero-fill means a **single-block** payload and its zero-extension
*inside that block* absorb the identical string and hash equal:
`hash_leaf(b"abc") == hash_leaf(b"abc\0")`. Above one block `pad10*1`
frames the length. This is safe because every caller's payload length is
fixed by the shape — 64 bytes for a node, `32·2^cap_depth` for a cap,
`rows · symbol` for a leaf — so no verifier ever accepts two lengths at
one call site; it is pinned, as an equality, by `padding_separates_prefixes`.
A fresh-sponge caller whose length is *data* rather than shape must
absorb the length itself.

**Why the payload has sixteen lanes.** The rules are for the recursive
verifier. A consumer's claim is over a flat item index — a coefficient of
`ū`, a column symbol, a digest half — and a region has to say where item
`c` landed. With items in all seventeen lanes that is
`(⌊2c/17⌋, 2c mod 17)`, a division by 17; with sixteen item lanes it is a
bit split, and with the payload from byte 0 of block 0 every region's
pieces factor at the block boundary with no wrap. Lane 16 is then fixed
or witness by block position: the tag and the padding are public
constants of the shape, and the salt is the one witness passenger.

### 4.2 Merkle trees

`morps_hash::merkle` builds and opens the commitment's trees. A tree has
`2^d` leaves, `d ≥ 0`.

- **Leaves.** Leaf `p` is `hash_leaf` (or `hash_leaf_salted`) of its
  payload; `leaf_hashes(n, leaf_len, fill)` hashes them in parallel
  through the streaming `LeafHasher`, which absorbs a leaf's segments
  exactly as one call would.
- **Nodes.** Parent of `(l, r)` is `hash_node(l, r)`: payload
  `left(32) ‖ right(32)` from byte 0 (rate bytes `[0, 32)` and
  `[32, 64)`, lanes 0–3 and 4–7), tag `0x11` at byte 128 of the one
  block. `tree_from_leaf_hashes` stores the tree flat, leaves first,
  each level after the one below, `2^{d+1} − 1` digests.
- **The cap.** A commitment is not a root: it is the tree's interior
  level at `cap_depth` (root = depth 0), `2^cap_depth` digests left to
  right (`merkle_cap`). The cap *is* the commitment: a level sends its
  entries as `Cap` messages, one digest each, as its first messages
  (`docs/proof-format.md` §2.1), so no hash of the cap is ever checked.
  `hash_cap` and domain `0x12` exist and are tested, and no production
  path calls them.
- **Cap depth.** `optimal_cap_depth(2^d, q)` minimizes the verifier's
  hash work for `q` query positions:
  `cost(c) = hash_permutations(2^c · 32) + q·(d − c)`, the cap's absorb
  plus the per-query path hashes, the first `c ∈ [0, d]` of equals. The
  opening's layout uses the same rule (`Layout::cap_depth`), fixed by
  the statement's `n_queries` rather than by how many distinct positions
  a proof's squeezes produced, so a colliding squeeze cannot move the
  tree's shape.
- **Paths.** `merkle_cap_paths(tree, 2^d, cap_depth, positions)` gives
  each position's `d − cap_depth` siblings, leaf level first, flat in
  query order; there is no sharing between paths.
  A verifier folds each leaf hash up its path into the matching cap
  entry (the query set, `morps_core::query::check`);
  `verify_cap_paths(2^d, cap_depth, cap, positions, leaf_hashes, paths)`
  (feature `testing`) is the tests' reference, the positions strictly
  ascending and the path list length-checked exactly.

## 5. Domain separation

Rate byte 128 of a **fresh** sponge message's first block — block 0's
side lane (§4.1) — names the context, so a digest produced in one place
can never be reinterpreted as another. A transcript item's tag sits in
lane 16 too, at the byte of the slot tag map that names its first slot
(§4).

| tag | context | opened on | owner |
| --- | --- | --- | --- |
| `0x01` | transcript item: one field element | live transcript | `morps-core/src/transcript.rs` (`TAG_SCALAR`) |
| `0x02` | transcript item: field-element slice | live transcript | `morps-core/src/transcript.rs` (`TAG_SCALARS`) |
| `0x03` | transcript item: opaque bytes (incl. the label and the public item) | live transcript | `morps-core/src/transcript.rs` (`TAG_BYTES`) |
| `0x04`–`0x0F` | **protocol message kinds** (see below) | live transcript | the `Message` impls, registered in `morps_core::channel::Tag` |
| `0x10` | Merkle leaf | fresh sponge | `morps_hash::domain::MERKLE_LEAF` (`hash_leaf`) |
| `0x11` | Merkle interior node | fresh sponge | `morps_hash::domain::MERKLE_NODE` (`hash_node`) |
| `0x12` | Merkle cap digest | fresh sponge | `morps_hash::domain::MERKLE_CAP` (`hash_cap`) |
| `0x13` | the prover's PRG: a stream's or a child seed's key message (§5.2) | fresh sponge | `morps_hash::domain::PROVER_PRG` (`prg::ProverSeed`) |
| `0x14` | application hashes, one-block fresh sponge ([`business-logic.md`](business-logic.md) §5) | fresh sponge | `morps_hash::domain::APPLICATION` |
| `0x15` | a family's key: the fresh-sponge hash of its manifest's bytes ([`family-key.md`](family-key.md) §3) | fresh sponge | `morps_hash::domain::FAMILY` |
| `0x16` | **the chain's accumulator**, not a domain: slot 0's tag-map entry on the first block of every transcript call after the opening, the previous call's digest in slots 0–1 (§3, §4) | live transcript | `morps_hash::TAG_CHAIN` |
| `0x17` | an application's never-proven hashes, payload `len_le64 ‖ data`, computed outside any relation; reserved so no MORPS context claims it. Not the `FIN` kind word `0x17`, which is a payload field inside a `0x14` hash | fresh sponge (the application's) | `morps_hash::domain::UNPROVEN` |
| `0x30`–`0x3F` | **protocol message kinds**, second range (see below) | live transcript | the PCS's block: `0x30`–`0x35` claimed by `morps_pcs::msg`, `0x36` by the query check's axis rounds, `0x37` by the samples' answers, `0x38` by the system protocol's landing, the rest held for it |
| `0x7F` | **not a tag**: lane 16's continuation marker on a block that continues a variable-length transcript item (§4) | live transcript | `morps_core::transcript::TAG_CONTINUE` |

`morps_hash::domain` registers the fresh-sponge bytes and is their only
claimant; `0x20` is reserved and never assigned, and `0x16` is the
chain's. No query
derivation hashes: the opening's positions are bits of squeezed
challenges (§5.1).

The protocol ranges are allocated by `morps_core::channel::Tag`, one
variant per kind, whose byte `morps_core::channel::Message::TAG`
absorbs as the framing byte ahead of the message's elements. Because
the tag fixes the arity, these carry **no length prefix** — the one
place §4's transcript rule is satisfied by the tag rather than by an
explicit length. Two ranges, `0x04..=0x0F` and `0x30..=0x3F`
(`Tag::is_protocol_tag`), with the fresh-sponge domains between them.
Current allocation:

| tag | kind | arity | declared in | carries |
| --- | --- | --- | --- | --- |
| `0x04` | `EqTail` | 2 | `morps_iop::keccak::msg` | chi-layer instance round `[q1, q2]` |
| `0x05` | `DenseTail` | 3 | `morps_iop::keccak::msg` | chi-layer z/y dense round `[c0, c2, c3]` |
| `0x06` | `Slices` | 5 | `morps_iop::keccak::msg` | early-termination slices |
| `0x07` | `ColsEqTail` | 1 | `morps_iop::lookup_encode::cols` | an eq-stripped linear round `[q1]`: the column fold's |
| `0x08` | `WitDenseTail` | 2 | `morps_iop::keccak::msg` | witness dense round `[c0, c2]` |
| `0x09` | `WitnessLeaf` | 1 | `morps_iop::keccak::msg` | witness terminal leaf (point-evaluation form only) |
| `0x0A` | `Evals` | 2 | `morps_iop::lookup_encode::msg` | the two reduced evaluations closing a lookup-encode phase |
| `0x0B` | `GateRound` | 3 | `morps_sumcheck::hadamard` | one round of the SC consumer's Hadamard sumcheck `[c0, c2, c3]` |
| `0x0C` | `RoundPair` | 2 | `morps_core::channel` | **shared** degree-2 round `(c0, c2)`: the core sumcheck engine, the lincheck, the lookup-encode tails, the selector and split rounds |
| `0x0D` | `Scalar` | 1 | `morps_sumcheck::linrows` | one scalar on its own: the lincheck's evaluation, a lookup-encode evaluation (the query check's landing and its position-bits claim included) or round scalar |
| `0x0E` | `FoldScalar` | 1 | `morps_sumcheck::fold` | one round scalar of one claim's fold stream |
| `0x0F` | `ClaimedSum` | 1 | `morps_core::channel` | **shared** claimed sum at a protocol's head: the lookup claimed sums, the query check's `T` and column-fold sums, the SC consumer's landing and tiles |
| `0x30` | `SHat` | 8 | `morps_pcs::msg` | eight orbit values of the opening's ring-switch message; `w/8 − 1` messages an opening, after `SHatHead` |
| `0x31` | `UBar` | 8 | `morps_pcs::msg` | eight entries `ū_j` of the opening's row RLC; `K/8` messages per opening, every one full (`K` is a multiple of eight, `ligero::layout::Layout::msg_len`) |
| `0x32` | `PowNonce` | 1 | `morps_pcs::msg` | the query phase's grind nonce, the `u64` in one element (§5.1) |
| `0x33` | `Cap` | 2 | `morps_pcs::msg` | one entry of a level's commitment cap, one digest in two elements; the cap is the commitment, sent entry by entry as the prover's first messages, in the clear. One digest per message: four fill a block's eight slots (§4 rule 2), so a cap of `2^c` entries takes `2^c / 4` blocks, and a cap of one or two entries needs no zero fill |
| `0x34` | `FoldNonce` | 1 | `morps_pcs::msg` | a row-sumcheck round's grind nonce, the `u64` in one element, after the round's `RoundPair` and before its challenge, in every row round of an opening whose fold grinds (§5.1) |
| `0x38` | `SystemLanding` | 3 | `morps_snark::system` | the system protocol's landing `[q, a, b]`, sent in the clear (`zk-pads.md` §5.2) |
| `0x35` | `SHatHead` | 7 | `morps_pcs::msg` | the first seven sent orbit values `t_1 … t_7` of the ring-switch message; one an opening, before the `SHat`s |
| `0x36` | `AxisTail` | 5 | `morps_iop::lookup_encode::query` | five coefficients of a query-axis round's eq-stripped polynomial; `⌈d/5⌉` a round of degree `d`, zero past `d` |
| `0x37` | `SampleAnswers` | 4 | `morps_core::cs` | the four answers of a fold round's two out-of-domain samples `[b_{1,0}, b_{1,1}, b_{2,0}, b_{2,1}]` ([`beep-opening.md`](beep-opening.md) §3.2): the commitment's after its cap, then one after each of the opening's row rounds but the last; clear at every mode |
| `0x39`–`0x3F` | — | — | **reserved** for the PCS's kinds | seven spare |

This table is a copy. The registry is the `Tag` enum in
`morps-core/src/channel.rs` — its discriminants are the bytes, its
`arity()` the arity column, its `name()` the kind column — and each
kind's struct is declared beside its protocol with the `message!`
macro, which asserts the struct's field count against `Tag::arity` at
compile time. Where the two disagree, the enum wins and this table is
stale; `morps-snark/tests/tag_registry.rs` pins them equal.

Tags are globally unique rather than per-protocol: they are bound into
the sponge, so a prover and verifier that disagree about a message's
kind diverge in their challenges instead of silently reinterpreting
each other. **Adding a kind means claiming a free tag in the registry,
and one arity per tag forever.**

Transcript item tags (`0x01`–`0x03`) and protocol message tags
(`0x04`–`0x0F`, `0x30`–`0x3F`) frame items *inside* a live transcript;
fresh-sponge domains use the `0x1x`/`0x2x` range between them, which
also holds the chain's `0x16`. `0x7F` is above all of them and names no
item at all, so a block's first lane-16 byte (its low seven bits)
distinguishes the kinds of transcript block (a call's accumulator, an
item's tag, a variable-length item's tag, a continuation, nothing) with
no side table. The first block of every transcript call carries `0x03`
(the opening's label) or `0x16` (the accumulator) at rate byte 128,
where a fresh-sponge hash carries its domain byte, so no fresh-sponge
domain can collide with a transcript call. Tested by
`domains_are_separated` and `is_protocol_tag_is_exactly_the_documented_ranges`.

### 5.1 Challenge derivation and the grind

**Batching challenges — independent coordinates.** A batch whose
members are *indexed* weights member `j` by the **eq tensor**
`eq(μ, bits(j))` over `ℓ = ⌈log₂ k⌉` coordinates, each coordinate its own
squeezed challenge (`morps_core::mle::tensor_weights`). The batch of
errors is multilinear in `μ` and nonzero when any member's is, so it
vanishes at a uniform `μ` with probability at most `ℓ/|F|`
(Schwartz–Zippel). The squeezes cost `⌈ℓ/2⌉` permutations (two challenges
a digest) and no proof bytes; a recursive verifier pays a challenge cell a
coordinate and the table's one multiplication an entry. Taken squeeze by
squeeze, as the round-by-round analysis takes challenges
(`accumulation-soundness.md` §2.4), each squeeze fixes at most two
coordinates of a multilinear and costs at most `2/|F|`. Two forms are
**unsound** and are not used: consecutive powers `λ^c` of one challenge as
an evaluation point (subset-sum collisions let a nonzero multilinear
vanish identically), and Frobenius powers `λ^{2^i}` as RLC weights
themselves (a linearized polynomial with an F₂-subspace of roots). As
implemented:

| site | schedule | error |
| --- | --- | --- |
| chi σ_x (×24) | three squeezed `x` coordinates | 3/\|F\| per layer |
| selector batch (`region::select`, k claims) | eq tensor over the claim index, `⌈log₂ k⌉` squeezed coordinates | ⌈log₂ k⌉/\|F\| |
| level lincheck claim rows (`morps_sumcheck::linrows`) | eq tensor over the row index | ⌈log₂ k⌉/\|F\| |
| witness tail's restated batch (n claims) | eq tensor over n + 1 slots, slot 0 the incoming claim at weight 1 (`morps_iop::keccak::prover::restated_weights`) | ⌈log₂(n+1)⌉/\|F\| |
| fold batch weights (the clear claims; `morps_sumcheck::fold`) | eq tensor over the claim index | ⌈log₂ k⌉/\|F\| |
| SC consumer's ties (`τ_tie`, `recursion::sc::tie_points`) | eq tensor over the tie index, the widest group's `lg_tie` coordinates | lg_tie/\|F\| |
| system checks' batch (`system::compile::pass`, n checks) | eq tensor at `λ`'s `⌈log₂(n+1)⌉` squeezed coordinates, written into the `p` program | ⌈log₂(n+1)⌉/\|F\| |
| system selector (`system`, 3 checks) | eq at two squeezed coordinates `(g₀, g₁)` | 2/\|F\| |
| fixed-bytes claims (`region::fixed`) | **one** point `ρ` of squeezed coordinates; each claim's point is a prefix of it (below) | m/\|F\| for a claim of m coordinates |
| opening batch (`morps_pcs::ligero::protocol::batch_coefficients`) | eq tensor at the Frobenius conjugates `(λ, λ², λ⁴, …)` of one squeeze | (2^ℓ − 1)/\|F\|, ℓ = 3 at `S` and `S₂` |

The opening's batch keeps the conjugates: its zero-knowledge
argument is stated over the one `λ` ([`zk-lincheck.md`](zk-lincheck.md)
§2, §4.4), and at `ℓ = 3` its `7/|F|` is above every round's floor. An
`ℓ = 0` batch (one member) squeezes nothing.

Every squeeze the chain and the fixed-bytes claims read is at most 32
bytes. Longer runs — a batch's coordinates, the opening's `n_queries`
positions — read the digests of `⌈n/2⌉` calls, each after the first the
accumulator alone (§4 rule 5), so every challenge in the stack is half of
a stock `SHA3-256` digest.

**The fixed-bytes claims' point — normative**
(`morps_iop::keccak::region::fixed`). A fixed-bytes claim pins the cells a
kind names in a box of hash instances to a public constant: with
`D = X − C` on the box times the kind's cut cells, it states

$$ P(\rho_{low}, \rho_{high}) = \sum_{h, l} eq(\rho_{high}, h)\, eq(\rho_{low}, l)\, D(h, l) = 0, $$

a multilinear polynomial in its `m = cut_lg + high_bits` coordinates,
zero as a polynomial exactly when `D` is zero (the cut map is injective:
its pieces partition the cut axis). **The two halves multiply as a
tensor** — the claim reaches the `Preimages` selector (the grind's the
`Hashes` one) as a carried claim whose weight is the box's accessor at
`ρ_high` times the pieces at `ρ_low` — so `P` is one multilinear in all
`m` coordinates.

*The schedule.* The claims squeeze **one** point `ρ` of `span`
coordinates, `span` the widest claim's `m` (`fixed::span`: 20 at `S`, 21 at
`S₂`). Each kind's shared `ρ_low` is the first `cut_lg` coordinates, and
each of its claims' `ρ_high` the next `high_bits` of them: **a claim's
whole point `ρ_low ‖ ρ_high` is a prefix of `ρ`**. Claims of different
kinds read the same coordinates, which lets a parent's dedup of its
child's owed points share their cells.

*The argument.* A false claim has `P ≢ 0`, and `P(ρ) = 0` with
probability at most `m/|F|` (Schwartz–Zippel on a multilinear of `m`
variables). The prover stays out of trouble only if **every** false claim
vanishes, so no union bound is needed: the error is at most `span/|F|`,
whatever the claims' correlation. Squeeze by squeeze it is at most
`2/|F|` a squeeze (above).

*The selector's batch.* The claims then enter a selector's batch, whose
point is squeezed **after** `ρ` (`prove_select` follows `prove_fixed`
in the pipeline), so once `ρ` is drawn each member's error is a fixed
field element and the batch is the ordinary argument; the two bounds
add.

*Ordering.* `ρ` is squeezed after everything a claim's `P` depends on is
fixed: `P` reads the committed tables (`Preimages = X ⊕ Shift(Y)`, and
`Hashes = Y` for the grind, `X = G·D + c` with `c` public) and the
public constants, nothing else. The commitment's cap is absorbed first,
and the fixed-bytes claims run after the statement's consumers, so `ρ`
follows the cap and every prover message that precedes it. A claim's
*value* is the verifier's own number at `ρ` — an inline constant's
extension and a box's mass, or a deferred vector's leaf, which the
accumulator carries at the same point — so the prover chooses nothing
the identity depends on after seeing `ρ`.

*What it costs a recursive verifier.* `⌈span/2⌉` squeezes and a
challenge cell a coordinate.

**Grinding on the transcript — normative.** The query phase's proof of
work is a condition on the transcript and no hash of its own. After the
last `UBar` message the prover absorbs the nonce as the one-element
`PowNonce` message (`0x32`), which ends `ū`'s wide call and opens a
step, the nonce at slot 2 after the accumulator; the step closes at the
next squeeze, and the **first state squeezed after the nonce** must have

$$ \text{lane}_1 \bmod 2^{g} = 0, \qquad g = \texttt{grind\_bits} \le 64, $$

lane 1 being rate bytes `8..16` of that state — the high 64 bits of the
block's first challenge, read little-endian. That challenge is query 0:
a position reads the low `log₂(codeword_len)` bits of each query
challenge's **low** lane (lanes 0 and 2 of a block, rule 5's digest
pair), so the grind bits are disjoint from every query bit and cost no
squeeze. Nothing is squeezed between `ū` and the nonce.

- **Prover** (`Transcript::grind`): clone the transcript as it stands
  before the nonce and do the nonce-independent part of the absorb once
  (the new step — `ū`'s call closed, the accumulator and the tag
  byte), then take the lanes the
  squeeze will permute with the nonce zero and the run's close in place
  (`Sponge::squeeze_input`). An attempt XORs the nonce into its lane and
  permutes: **one permutation per attempt**, at any slot (the close fits
  the nonce's block, §4 rule 4). The
  search is `morps_hash::grind::Grind`'s, consecutive nonces two at a
  time in the two halves of the NEON registers on aarch64 with the SHA3
  extension. There a dedicated kernel holds the nonce-zero lanes once
  and per attempt pair builds only the nonce lane: round 1 computes only
  what the nonce reaches (it moves one column parity, so 11 lanes after
  ρπ), rounds 2–23 run the XKCP ARMv8 round loop with the state in
  registers, and of round 24 only the tested lane's χ is computed. Every
  other target permutes whole states
  (`morps_hash::batch::permute_batch`). The winner is the smallest
  nonce, and is then sent as the message it is: a grind of at most 8
  bits is scanned serially on the calling thread; a longer one in
  pieces taken in order from an atomic counter by one worker per
  thread, each piece scanned to its first winner, which lowers a shared
  bound, and a worker stops at a piece starting at or past the bound.
  Every piece below the smallest winner is scanned, so the result does
  not depend on the thread count or the timing.
- **Verifier**: absorb the nonce, squeeze the `n_queries` query
  challenges, and check the first one's lane 1 (the query set's grind,
  `verifier-artifact-format.md` §3.1). The nonce
  itself is not an input to anything — the challenge already depends on
  it.
- `g = 0` is no grinding: nonce 0, no search, and the check passes.
- `g` is in the opening's statement (the artifact's opening record), so
  a proof ground for `g` does not verify against `g′ ≠ g`.

**The row rounds' grind — normative.** Each row-sumcheck round of the
opening is ground `g_fold` bits (`pcs-interface.md` §9, the same for
every round, `0` for none). After the round's `RoundPair` message the
prover absorbs the one-element `FoldNonce` message (`0x34`) — slot 4 of
the round's step, after the accumulator's two slots and the pair's two —
the step closes at the next squeeze, and of the two challenges squeezed
from that step's digest the
**first is `α_i`** (lanes 0–1, all 128 bits) and the **second carries the
grind bits**:

$$ \text{lane}_3 \bmod 2^{g_{\mathrm{fold}}} = 0, \qquad g_{\mathrm{fold}} \le 64, $$

lane 3 being rate bytes `24..32` — the high 64 bits of the second
challenge. The grind bits and `α_i` are disjoint bits of one permutation
output, so a prover hunting a bad `α_i` pays `2^{g_fold}` permutations
an attempt, and the grind costs no permutation of its own: the round's
block absorbs and permutes once, as an unground round's does. (Grinding
on `α_i`'s own bits would tax nothing: a bad `α_i` with clear bits costs
one attempt like any other.) The column rounds are not ground.

- **Prover** (`Transcript::grind_second`): the query grind's kernel
  reading lane 3 in place of lane 1 (`Grind::reading`) — the lanes the
  squeeze after the nonce permutes, prepared once, and per attempt the
  nonce XORed in and one permutation; the winner is the smallest nonce
  whose second challenge passes `grind_ok`, by the same search.
- **Verifier**: the row half reads the nonce and squeezes `α_i` and the
  grind's challenge; the query half checks the nonce a widened `u64`
  and the challenge's lane 1 (`g_fold` bits zero), after
  the query phase's grind.
- `g_fold` is in the opening's statement (a level's tape's grind
  claims, fixed by its key), and
  whether the nonces are on the wire is a function of it, so every
  verifier domain walks one layout.

**In a recursion** each zero claim of the child's query set is a fixed-bits claim
(`morps_iop::keccak::region::fixed::Kind::Zero`): the grind is a fixed-bits
claim on `Hashes` — `g` bits of one lane of one transcript state are zero
— and the nonce's high half, which the native verifier refuses nonzero
(`proof-format.md` §3.3), is a fixed-bits claim on `Preimages`: bytes
8–15 of the nonce's slot are zero. The row rounds' are the same two
claims over a box of the rounds' blocks: lane 3's low `g_fold` bits of
each round's state on `Hashes`, and bytes 8–15 of each round's slot 4 on
`Preimages`.

**Query derivation.** The opening's query positions come off the live
transcript and out of no hash at all. After the grind nonce is absorbed,
`morps_pcs::ligero::protocol` squeezes `n_queries` challenges and takes
the low `log_domain` bits of each, then sorts and deduplicates them
(`query_positions`). There is **no fresh-sponge call in the query
phase**: the whole derivation is a mask over challenges the transcript
has already produced, which a recursive circuit sees as bit selection off
transcript squeezes.

Two properties are load-bearing. **The cap depth is fixed by the
statement's `n_queries`**, not by how many distinct positions survived
the dedup (`Layout::cap_depth`; `verify_query_half` takes `n_queries`), so
a colliding squeeze cannot move the tree shape — a prover cannot grind
toward a cheaper Merkle tree. And **distinctness is nobody's check**:
each of the `n_queries` squeezes is an independent uniform trial, so a
δ-far codeword survives with probability at most `(1−δ)^{n_queries}`;
collisions waste trials and never break the bound, and the dedup is a
completeness convenience so the opening batches sorted distinct
positions. The nonce is what a prover could regrind to reroll the whole
set, and that channel is taxed at `2^g` per attempt — except at `g = 0`,
where any nonce is accepted and rerolling is free, so a shape should keep
a nonzero grind at query points or budget the free channel into the
query count.

### 5.2 The prover's randomness

Every value a hiding proof draws — the level's pads, the PCS's mask
columns `Z₁, Z₂`, its pad block `π`, its random row `R`, its query
padding and its leaf salts — comes from **one 256-bit seed per proof**,
`morps_hash::prg::ProverSeed`, expanded by the sponge as an XOF. Nothing
else in the workspace is a source of prover randomness:
`morps_field::testing::{SplitMix, Xorshift}` make test data and
implement no trait a prover accepts.

**Where a seed comes from.** A production proof's seed is fresh OS
randomness, one draw per proof: the harness draws 32 bytes through
`getrandom` (a failed draw is its error, never a fixed seed) and hands
the seed to the prover; in a wasm build that harness is the embedder's
. Prover code reads no randomness of its own (no IO in prover or
verifier code), and no prover crate, nor the decider, depends on
`getrandom`. Tests, fixtures, benches and the fixed-point
chain use the **pinned seed**, `ProverSeed::pinned(i)`, child `i` of a
public constant: their proof bytes are reproducible, so the pins mean
something — and those proofs hide nothing. A library function that
proves at the pinned seed without its caller naming it is behind a
feature: `fixtures` (the canned inputs of `recursion::fixtures`) or
`testing` (the chain, `ProverSetup::firsts`). The test chain proves its `k`-th proof at
`ProverSeed::pinned(0).child("fixed_point.level", k)`.

**Spent by value.** `ProverSeed` is neither `Clone` nor `Copy`, and the
prover's entry points (`morps_snark::prove`,
`ZkPcs::commit`,
`morps_snark::recursion::proof::prove_proof`) take it by value, so a seed is
spent on one proof. A caller that needs several from one seed derives
them with `ProverSeed::child(label, index)`.

**Labelled streams.** `ProverSeed::stream(label)` is one purpose's
randomness, independent of every other label's, so reordering one
purpose's draws, or adding a purpose, moves no other purpose's values.
The labels in use:

| label | drawn by | fills |
| --- | --- | --- |
| `level.pads` | `morps_snark::pads` (the padded prover) | the IOP pads `m`, one per padded element, then the system pads and the two free cells |
| `pcs.mask` | `ligero::commit::commit_from` | the mask columns `Z₁, Z₂`, every support row |
| `pcs.pad` | the same | the pad block `π` (ζ is derived) |
| `pcs.random_row` | the same | the random row `R`, every live cube column |
| `pcs.query_pad` | the same | the query padding block, every row |
| `pcs.salt` | the same | one 16-byte salt per Merkle leaf |

**Construction.** The key message is the fresh-sponge format (§4.1)
under domain `0x13` over

```
seed (32) ‖ kind (1: 0 stream, 1 child) ‖ index (8, LE) ‖ len(label) (8, LE) ‖ label
```

(a stream's index is 0). A child seed is the message's SHA3-256 digest.
A stream squeezes the finalized state at the **full rate**, 136 bytes
per permutation, permuting between blocks, SHAKE-style — unlike the
transcript, whose squeeze is capped at 32 bytes (§4 rule 5), because
nothing ever arithmetizes this read. Its first 32 bytes are the digest.
The capacity (512 bits) is never output, so a stream is a sponge XOF
keyed by 256 secret bits, and the domain byte separates its key
messages from every Merkle hash and every transcript (§5). Of what it
draws, only an opened leaf's salt reaches the wire as drawn; the rest
enters a proof only through the padded values it hides. Its permutations are counted by
`perm_count` like any other (§6). Pinned by `prg`'s
`the_construction_is_the_documented_one` and
`streams_are_separated_and_segmentation_invariant`.

## 6. Cost model

A fresh-sponge hash of `payload_len` payload bytes — **payload alone;
the tag and a hiding leaf's salt are side channel** — costs

```
hash_permutations(payload_len) = max(1, ⌈payload_len / 128⌉)
```

permutations, and `salted_permutations` is the same count floored at
`MIN_SALTED_BLOCKS = 4` (§4.1's one exception). The count is exact rather
than a model: the digest IS stock SHA3-256 of §4.1's byte string, so the
string's block count is the permutation count.
`permutation_counts_match_the_model` (`morps-hash/tests`) pins both
functions against the live counter — for nodes, caps of 1 to 256
entries, leaves across every block boundary the format has, and salted
leaves against the plain leaves of the same symbols.

The PCS cost model (`morps_pcs::shape`) prices the same absorbs through
the same functions, and its objective is the verifier's permutations
(`Costs::verifier_perms`), so a change here can move which shape the
search picks. A transcript's permutation count is its schedule's, one
per block of its calls (`absorb::Image::perms`, §4): a step is one, a
wide call one more than its item blocks (the accumulator's), an empty
call one per extra digest a squeeze run reads (rule 5), and the opening
its blocks. A run of `k` one-element messages before a challenge is
`⌈k/6⌉` steps (`morps_sumcheck::fold::round_blocks`), and a round one
permutation; `morps_core::absorb`'s `a_round_is_one_permutation` pins
these counts.

`perm_count()` totals permutations process-wide, sharded across 64
cache-line-padded atomics, because a single global atomic serializes
parallel Merkle hashing on one cache line. The counter, its increments
and `perm_count` exist only under `morps-hash`'s feature `testing`:
a production build counts nothing, and code that reads a count
does not compile without the feature. Every crate whose tests, examples
or benches read it enables the feature through its dev-dependencies
(`morps-snark`'s `testing` turns it on for `ChainProof::stats`).

## 7. What is SHA3-256

Every fresh-sponge digest is **FIPS-202 SHA3-256 of §4.1's absorbed
string** — `framed(tag, payload, salt)`. Any off-the-shelf library
reproduces every Merkle leaf, node and cap digest from that byte string
and nothing else; `fresh_sponge_hashes_are_fips202` pins the wrappers
against the stock `sha3` crate across block boundaries, salted leaves
included, plus the published SHA3-256 empty-message vector;
`morps-hash/examples/merkle_bench.rs` asserts a whole tree root equal to
a stock-crate build of the same tree; and `python/morpsa`'s
`test_fresh_sponge_hash_format` reproduces them with `hashlib` alone.

**Every transcript call is SHA3-256 of its string** (§4), and every
challenge is one half of a call's digest: the transcript is a chain of
SHA3-256 evaluations, each after the first taking the previous digest as
its first item (§3). It is the same permutation and the same XOR absorb
rule as the fresh-sponge hashes, framed per §4, so the recursive
verifier arithmetizes exactly one absorb semantics. There is
no other Fiat–Shamir object: a protocol that wants challenges takes a
handle on the caller's transcript (`morps_core::channel`).

## 8. Invariants for reviewers

1. **Fresh-sponge digests are FIPS-202 of §4.1's absorbed string.**
   `fresh_sponge_hashes_are_fips202` pins every wrapper against the
   stock `sha3` crate and a published vector;
   `the_absorbed_string_is_the_layout_it_claims` pins the layout byte by
   byte, salt lanes included; `merkle_bench` asserts tree-root equality;
   and `test_fresh_sponge_hash_format` pins the same digests from
   `hashlib` alone. A change that breaks these is a change of hash
   function. **§4.1's rules live in one place**: `morps_hash::Framed` is
   the only implementation of the side channel, and the wrappers and
   `LeafHasher` all go through it, so a streamed message and the same
   bytes in one call absorb identically. `morps_hash::rate_blocks` is
   `framed` closed by the FIPS padding, one block a permutation; the
   Keccak witness (`morps_iop::keccak::sponge`) lays its hashes out from it,
   and `sponge_inputs_agree_with_the_hashers` checks the chain it runs
   ends at the hashers' digests per class.
2. **The transcript byte-KATs.** `kat_bytes_are_stable` pins the
   framing path; `kat_bytes_cross_blocks` pins the raw multi-block and
   absorb-after-squeeze paths beneath it;
   `a_single_run_is_sha3_of_its_framing` and
   `every_call_is_sha3_of_its_string` pin §4's call strings against a
   second implementation of the calls and a foreign SHA3; and
   `morps_core::absorb`'s `the_image_replays_the_live_transcript` and
   `the_payload_carries_items_and_zero_fill_only` pin that the
   recursion's replay of the framing is the live one's, byte for byte,
   with nothing but items in the payload slots.
   `padded_duplex_challenges_are_sha3` and `a_long_run_reads_digest_pairs`
   pin §4 rule 5. The `wire_stability` vectors pin the protocol bytes
   above them. Moving any of these is a deliberate protocol change,
   called out in the commit that makes it.
3. `permute_lanes` is the **only** call site of the Keccak permutation
   in the hashing code (§1); `morps_iop::keccak` is the witness
   generator's reference copy and `Sponge::shaping` is not a hash.
4. Variable-length **transcript** absorptions carry a length, in lane 16
   and never in a payload slot (§4 rules 1 and 3); fresh-sponge hashes
   do NOT (padding frames them).
5. **Every transcript path goes through `Framing` and the chain** (§3,
   §4): a path that bypasses them breaks the SHA3 equivalence of every
   later call and the block form the extraction reads.
6. **Fiat–Shamir ordering.** The commitment (its cap) and all statement
   data are bound before any challenge that depends on them is squeezed,
   and every prover-supplied scalar entering a claim is absorbed before
   the challenge that batches or checks it. A verifier that squeezes a
   challenge before absorbing the commitment lets the prover commit
   error tables in the kernel of the known weights.
7. **Extraction weights are challenge-free and shape-only.** The tables
   a hash claim reads (`Preimages`, `Hashes`), their regions and their
   fixed bytes are functions of the public shape and schedule
   (`docs/hash-layout.md`); a weight that depends on witness data, or a
   matrix entry that depends on a challenge, is a spec violation. Every
   state weight a hash claim hands the Keccak chain vanishes at the
   ghost cells (`x ≥ 5` or `y ≥ 5`).
8. Timing runs and permutation-count runs are both valid — the counter
   is sharded — but a *new* global counter would silently reintroduce
   the contention §6 avoids.
9. **Prover randomness comes from a `ProverSeed` and nowhere else**
   (§5.2): a prover function that takes a generic rng, or draws from a
   test generator, makes its masks recomputable from whatever seeded it.
