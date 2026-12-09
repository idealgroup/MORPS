"""MORPSP01, the proof file, per docs/proof-format.md (sections 1, 3, 4
and 9).

A proof is read against its verifier: the artifact `A` fixes the
schedule S(A), the (tag, arity) of every message the verifier reads, so
the file carries the messages' elements in that order with no tags and
no lengths, then a trailer of what is never absorbed -- the opened
columns and their Merkle siblings -- and, for a parent's prover only, the
child's deferred outputs (section 3.8), which no verifier reads:

    magic     8     "MORPSP01"
    artifact  32    H(A)
    public    u32 || 32 or 64 + 16 n_params bytes: the key, or the key, the parameters and the state
    label     u32 || the label's bytes
    stream    16 per element of S(A)'s messages, in order
    count     u32 n, 1 <= n <= n_queries
    columns   n x (salt || the leaf payload)
    siblings  n*L digests of 32 bytes, column-major
    deferred  nothing, or u32 d >= 1 || d elements of 16 bytes

A column's salt is the artifact's mode's (section 3.5; artifact.Mode):
16 bytes under a MORPSA20 artifact (a padded level, opened over the
hiding PCS), none under a MORPSC20 one (its clear twin, opened over the
plain PCS). The magic is MORPSP01 either way: the framing follows the
artifact the header names.

Every integer is little-endian; nothing is padded; nothing follows the
deferred outputs. One proof has one byte string: encode(decode(b)) == b
for every b that decodes. The deferred outputs are unauthenticated: this
decider reads their framing and ignores their values.

**The opening record** (section 3.4) is the numbers that size the
proof's trailer. It never comes from the proof: it is what the artifact's
tape states (its query set, artifact.opening_of), so every
entry point here takes a level's artifact (artifact.LevelArtifact) and
reads it as `art.level.opening`.

    decode(data, art) -> ProofFile             raises a FileError
    encode(proof, art) -> bytes                its inverse
    schedule(art) -> [(tag, arity)]            S(A)
    verify_transcript(data, art, after) -> positions
                                               raises a FileError or interp.Reject
    ProofFile.advice() -> TrailerAdvice        the trailer as the tape's advice

A column is kept as its wire bytes, the Merkle leaf's preimage: every
byte string is a column, so the Rust encoder's one refusal of a column
(FileError::OffP, a typed P-row symbol outside P) has no counterpart
here.
"""

from collections import namedtuple

from . import f128
from .artifact import TAG_CAP, TAG_FOLD_NONCE, TAG_POW_NONCE
from .interp import ListReplay, Reject, Setup
from .sponge import (
    MERKLE_LEAF,
    MERKLE_NODE,
    Transcript,
    fresh_hash,
    grind_ok,
    is_public_len,
)

MAGIC = b"MORPSP01"
ELEM_BYTES = 16
DIGEST_BYTES = 32
# The full packing width: every row's symbol is sixteen bytes on the wire.
MAX_SLOTS = 128


LO_64 = (1 << 64) - 1


# ------------------------------------------------------------ the errors
#
# One class a rule of section 4, mirroring morps_artifact::file::FileError's
# variants: a reader that refuses a file says which rule it broke.


class FileError(Exception):
    """A file refused by a rule of docs/proof-format.md section 4, or,
    encoding, a proof with no byte form."""


class BadMagic(FileError):
    """Step 1 (FileError::Magic): not a MORPSP01 file."""


class WrongArtifact(FileError):
    """Step 2 (FileError::Artifact): the header names another artifact.
    Refused before the stream is read."""


class BadPublic(FileError):
    """Step 3 (FileError::Public): a public item of no admitted length
    (sponge.is_public_len), or, at decide, not its role's
    (interp.public_len_is_the_roles)."""

    def __init__(self, length):
        super().__init__(f"a public item of {length} bytes")
        self.length = length


class Truncated(FileError):
    """Steps 3-4 (FileError::Truncated): a section, or a length prefix,
    runs past the end of the file. `what` names the section, as the Rust
    reader does."""

    def __init__(self, what):
        super().__init__(f"truncated in the {what}")
        self.what = what


class BadNonce(FileError):
    """Step 4, section 3.3 (FileError::Nonce): a nonce element's high
    eight bytes are not zero -- the query phase's or a row round's
    (0x34), the non-canonical elements."""


class BadCount(FileError):
    """Step 5 (FileError::Count): n = 0 or n > n_queries."""

    def __init__(self, n):
        super().__init__(f"{n} columns")
        self.n = n


class BadTail(FileError):
    """Step 6 (FileError::Tail): the trailer is not exactly n columns and
    n*L siblings long."""

    def __init__(self, expected, got):
        super().__init__(f"the trailer is {got} bytes after the count, the shape gives {expected}")
        self.expected, self.got = expected, got


class BadDeferred(FileError):
    """Step 7, section 3.8 (FileError::Deferred): the deferred outputs'
    count is zero, or the bytes after it are not that many elements."""

    def __init__(self, count, got):
        super().__init__(f"{count} deferred outputs, and {got} bytes after their count")
        self.count, self.got = count, got


class BadShape(FileError):
    """FileError::Shape: an artifact with no proof file (a tape with no
    level part, a schedule not ending on the nonce), or, encoding, a value
    that is not the shape's -- a read of another tag or arity, a column or
    a path of another length, a label too long for its prefix. (Section
    3.4's consistency checks are the artifact's loader's:
    artifact.ArtifactError, rules L1 and L3.)"""


# What verify_transcript refuses past the reader: each is an interp.Reject,
# the package's one verdict, subclassed so a test can name the check.


class Lockstep(Reject):
    """The walk did not end on the challenge the Rust verifier squeezes
    after the whole schedule (`after`). Every absorbed byte of the stream
    is behind it."""


class Grind(Reject):
    """A grind's challenge's lane 1 does not end in its bits' zeros
    (docs/hash-function.md section 5.1): the first query challenge's
    grind_bits, or a row round's -- the challenge after its alpha_i, the
    one squeezed second after its FoldNonce -- fold_grind_bits
    (docs/pcs-interface.md section 9)."""


class Positions(Reject):
    """The distinct query positions do not number n: the trailer opens
    other columns than the queries name (morps_core::query::Advice::open)."""


class Merkle(Reject):
    """A column's leaf hash does not reach its cap entry through its
    siblings."""


# ------------------------------------------------ the record and the shape

# The opening record is the artifact's tape's: artifact.Opening, read off
# its query set (artifact.opening_of) as art.level.opening.


def schedule(art):
    """Section 1's S(A): the (tag, arity) of every read event of `art`
    (kinds 0 and 6), the query half's nonce last."""
    return [(e[1], e[2]) for e in art.events if e[0] in ("read", "read_clear")]


class FileShape:
    """What a reader holds before it reads a byte (section 4, and
    morps_artifact::file::FileShape): H(A), S(A), the cap's length, O, the
    opening record its tape states, and the salt its mode gives a column.
    Every length of the file but n follows from it.

    `art` is a level's artifact, decoded: its loader held the cap a power
    of two (docs/verifier-artifact-format.md section 11 L1), so what is
    left here is the schedule ending on the nonce."""

    def __init__(self, art):
        if not hasattr(art, "level"):
            raise BadShape("a tape with no level part opens no commitment: it has no proof file")
        self.artifact = art.hash
        self.record = art.level.opening
        if self.record is None:
            raise BadShape("a tape with no query set states no opening record")
        self.salt_bytes = art.mode.salt_bytes
        self.schedule = schedule(art)
        self.cap_len = sum(1 for t, _ in self.schedule if t == TAG_CAP)
        if self.schedule[-1] != (TAG_POW_NONCE, 1):
            raise BadShape("the schedule does not end on the nonce")

    def stream_bytes(self) -> int:
        return ELEM_BYTES * sum(a for _, a in self.schedule)

    def path_len(self) -> int:
        """L, a column's sibling digests: log_domain - log2 cap_len."""
        return self.record.log_domain - (self.cap_len.bit_length() - 1)

    def column_bytes(self) -> int:
        return self.salt_bytes + self.record.payload_bytes()

    def tail_bytes(self, n) -> int:
        return n * self.column_bytes() + DIGEST_BYTES * n * self.path_len()


# ------------------------------------------------------------ the file

Header = namedtuple("Header", "artifact public label")
Header.__doc__ = """The run a file names (section 3.1): H(A), the public
item that follows the label into the sponge, and the label. None of it
is trusted: the hash selects, the other two are the first two absorbs."""


class ProofFile:
    """A decoded file: the header; the reads, (tag, [values]) in
    schedule order -- interp.ListReplay's contract -- the nonce's read
    last; the columns, (salt, payload bytes) in ascending position, the
    salt b"" under a clear artifact; the
    siblings, column i's L digests leaf level first, flat; the deferred
    outputs (section 3.8), elements, empty when the file carries none."""

    def __init__(self, header, reads, columns, siblings, deferred=()):
        self.header, self.reads, self.columns, self.siblings = header, reads, columns, siblings
        self.deferred = list(deferred)

    @property
    def nonce(self) -> int:
        tag, vals = self.reads[-1]
        assert tag == TAG_POW_NONCE
        return vals[0]

    def cap(self):
        """The cap: each 0x33 read's two elements are one digest's two
        little-endian halves."""
        return [f128.to_bytes(v[0]) + f128.to_bytes(v[1]) for t, v in self.reads if t == TAG_CAP]

    def advice(self):
        """The trailer as the tape's advice (morps_core::query::Opened::advice)."""
        return TrailerAdvice(self)


class TrailerAdvice:
    """The trailer read as advice (morps_core::query::Advice::open): one
    block, the query set's, expanded to squeeze order with repeats -- each
    query's column (one element a row), then its salt when the set is
    salted, then its siblings (two elements a digest, leaf level first). The
    trailer holds each distinct position once, ascending; a second block
    runs out."""

    def __init__(self, pf):
        self.pf, self.read = pf, False

    def open(self, positions, rows, salted, levels):
        cols, wire = self.pf.columns, sorted(set(positions))
        if self.read or len(wire) != len(cols):
            raise Reject(f"the trailer opens {len(cols)} columns, the queries {len(wire)}")
        self.read = True
        path = len(self.pf.siblings) // len(cols)
        col = {p: i for i, p in enumerate(wire)}
        out = []
        for p in positions:
            payload = cols[col[p]][1]
            out += [f128.from_bytes(payload[k : k + ELEM_BYTES]) for k in range(0, len(payload), ELEM_BYTES)]
        if salted:
            out += [f128.from_bytes(cols[col[p]][0]) for p in positions]
        for p in positions:
            for d in self.pf.siblings[col[p] * path : (col[p] + 1) * path]:
                out += [f128.from_bytes(d[:16]), f128.from_bytes(d[16:])]
        return out

    def done(self):
        return self.read


class _Cursor:
    """A byte cursor that refuses a read past the end, naming the
    section."""

    def __init__(self, b):
        self.b, self.pos = b, 0

    def take(self, n, what):
        if self.pos + n > len(self.b):
            raise Truncated(what)
        s = self.b[self.pos : self.pos + n]
        self.pos += n
        return s

    def u32(self, what):
        return int.from_bytes(self.take(4, what), "little")

    def left(self):
        return len(self.b) - self.pos


def _check_nonces(reads) -> None:
    """Every nonce read -- each row round's (0x34) and the query phase's
    (0x32), the last -- is a widened u64."""
    if any(v[0] >> 64 for t, v in reads if t in (TAG_POW_NONCE, TAG_FOLD_NONCE)):
        raise BadNonce("a nonce element's high half is not zero")


def decode(data: bytes, art) -> ProofFile:
    """Read a file by section 4's steps: the magic; the header's artifact
    hash against H(A), before the stream; the public item's and the
    label's lengths, each checked against what remains; exactly S(A)'s
    stream, its nonce's high half zero; n; n columns and n*L siblings;
    then the end, or the deferred outputs, a count d >= 1 and exactly d
    elements. Raises the FileError of the first rule the bytes break."""
    shape = FileShape(art)
    opening = shape.record
    r = _Cursor(data)
    try:
        magic = r.take(8, "magic")
    except Truncated:
        raise BadMagic("not MORPSP01") from None
    if magic != MAGIC:
        raise BadMagic("not MORPSP01")
    artifact = r.take(32, "artifact hash")
    if artifact != shape.artifact:
        raise WrongArtifact("the header names another artifact")
    public_len = r.u32("public item's length")
    if not is_public_len(public_len):
        raise BadPublic(public_len)
    public = r.take(public_len, "public item")
    label = r.take(r.u32("label's length"), "label")
    stream = r.take(shape.stream_bytes(), "stream")
    reads, at = [], 0
    for tag, arity in shape.schedule:
        vals = [f128.from_bytes(stream[at + ELEM_BYTES * k : at + ELEM_BYTES * (k + 1)]) for k in range(arity)]
        reads.append((tag, vals))
        at += ELEM_BYTES * arity
    _check_nonces(reads)
    n = r.u32("column count")
    if n == 0 or n > opening.n_queries:
        raise BadCount(n)
    expected = shape.tail_bytes(n)
    if r.left() < expected:
        raise BadTail(expected, r.left())
    payload = opening.payload_bytes()
    columns = [(r.take(shape.salt_bytes, "columns"), r.take(payload, "columns")) for _ in range(n)]
    siblings = [r.take(DIGEST_BYTES, "siblings") for _ in range(n * shape.path_len())]
    deferred = []
    if r.left():
        d = r.u32("deferred outputs' count")
        if d == 0 or r.left() != ELEM_BYTES * d:
            raise BadDeferred(d, r.left())
        deferred = [f128.from_bytes(r.take(ELEM_BYTES, "deferred outputs")) for _ in range(d)]
    return ProofFile(Header(artifact, public, label), reads, columns, siblings, deferred)


def encode(proof: ProofFile, art) -> bytes:
    """Write a file: decode's inverse. Raises the FileError of the rule
    the proof breaks -- another artifact, a public item of another
    length, a nonce with a high half, n out of range -- or BadShape for
    anything else not the shape's."""
    shape = FileShape(art)
    opening = shape.record
    h = proof.header
    if h.artifact != shape.artifact:
        raise WrongArtifact("the header names another artifact")
    if not is_public_len(len(h.public)):
        raise BadPublic(len(h.public))
    if len(h.label) >= 1 << 32:
        raise BadShape("a label over 4 GiB")
    if [(t, len(v)) for t, v in proof.reads] != shape.schedule:
        raise BadShape("the reads are not the schedule's")
    if any(not 0 <= x < 1 << 128 for _, v in proof.reads for x in v):
        raise BadShape("a value that is not an element")
    _check_nonces(proof.reads)
    n = len(proof.columns)
    if n == 0 or n > opening.n_queries:
        raise BadCount(n)
    if len(proof.siblings) != n * shape.path_len() or any(len(d) != DIGEST_BYTES for d in proof.siblings):
        raise BadShape(f"{len(proof.siblings)} siblings for {n} columns of {shape.path_len()} levels")
    out = bytearray(MAGIC)
    out += h.artifact
    out += len(h.public).to_bytes(4, "little") + h.public
    out += len(h.label).to_bytes(4, "little") + h.label
    for _, vals in proof.reads:
        for v in vals:
            out += f128.to_bytes(v)
    out += n.to_bytes(4, "little")
    for i, (salt, payload) in enumerate(proof.columns):
        if len(salt) != shape.salt_bytes or len(payload) != opening.payload_bytes():
            raise BadShape(f"column {i} is {len(salt)} + {len(payload)} bytes, not {shape.column_bytes()}")
        out += salt + payload
    for d in proof.siblings:
        out += d
    if proof.deferred:
        if len(proof.deferred) >= 1 << 32 or any(not 0 <= x < 1 << 128 for x in proof.deferred):
            raise BadShape("deferred outputs with no byte form")
        out += len(proof.deferred).to_bytes(4, "little")
        for v in proof.deferred:
            out += f128.to_bytes(v)
    return bytes(out)


# ------------------------------------------------ the transcript's checks


def _walk(art, proof):
    """The whole schedule on the transcript: the label, then the
    public item, then the tape's events, every read
    served by an interp.ListReplay over the decoded reads. Returns the
    challenges and the one squeezed after them."""
    t = Transcript.keyed(bytes(proof.header.label), bytes(proof.header.public))
    replay = ListReplay(proof.reads)
    chs = []
    for ev in art.events:
        if ev[0] in ("read", "read_clear"):
            vals = replay.get(ev[1], ev[2])
            if vals is None:
                raise Lockstep(f"the reads run out at {ev[1]:#04x}")
            t.absorb_tagged(ev[1], vals)
        elif ev[0] == "squeeze":
            chs.append(t.challenge())
    if not replay.exhausted():
        raise Lockstep("reads the schedule never made")
    return chs, t.challenge()


def fold_grinds(events, chs):
    """The challenges carrying the row rounds' grind bits
    (docs/pcs-interface.md section 9): each the second squeeze after a
    FoldNonce read -- the first is the round's alpha_i -- out of `chs`,
    the walk's challenges in squeeze order."""
    out, at, pending = [], 0, 0
    for e in events:
        if e[0] == "read_clear" and e[1] == TAG_FOLD_NONCE:
            pending = 2
        elif e[0] == "squeeze":
            if pending:
                pending -= 1
                if pending == 0:
                    out.append(chs[at])
            at += 1
    return out


def verify_transcript(data: bytes, art, after: int):
    """Every hash in a proof, by a second implementation (section 9).

    Decode the file; walk the whole schedule under the header's label and
    public item, which must end on `after`, the challenge the Rust
    verifier squeezes next;
    then the grind on the first query squeeze and each row round's on the
    challenge after its alpha_i (fold_grinds); the positions,
    lo_64(sigma_k) mod 2^log_domain sorted and deduplicated, which must
    number n; and each column's leaf hash, fresh_hash(0x10, payload,
    salt), walked up its siblings with 0x11 to its entry of the cap, the
    0x33 reads' digests. A clear artifact's column has no salt, and its
    leaf is the unsalted message (docs/hash-function.md section 4.1:
    nothing in the side lanes), not a salted one with a zero salt.

    `after` is checked first: it is the lockstep with the Rust verifier,
    and it stands behind every absorbed byte, so a moved stream element
    is refused there, while the trailer, which is never absorbed, is
    refused by the Merkle walk. Not checked, and Rust-only: the level's
    tape itself (its z nodes, section 9) and the fold against Enc(u-bar).

    Returns the positions; raises a FileError or an interp.Reject."""
    proof = decode(data, art)
    opening = art.level.opening
    chs, last = _walk(art, proof)
    if last != after:
        raise Lockstep(f"the walk ends on {last:032x}, the verifier on {after:032x}")
    queries = chs[-opening.n_queries :]
    if not grind_ok(queries[0], opening.grind_bits):
        raise Grind(f"the first query challenge misses the {opening.grind_bits}-bit grind")
    fold_bits = opening.fold_grind_bits
    for i, c in enumerate(fold_grinds(art.events, chs)):
        if not grind_ok(c, fold_bits):
            raise Grind(f"row round {i}'s challenge misses the {fold_bits}-bit fold grind")
    mask = (1 << opening.log_domain) - 1
    positions = sorted({(c & LO_64) & mask for c in queries})
    if len(positions) != len(proof.columns):
        raise Positions(f"{len(positions)} distinct positions, {len(proof.columns)} columns")
    cap = proof.cap()
    depth = len(proof.siblings) // len(proof.columns)
    for i, (pos, (salt, payload)) in enumerate(zip(positions, proof.columns)):
        # b"" is the unsalted leaf: `framed` reads an empty salt as none.
        h, p = fresh_hash(MERKLE_LEAF, bytes(payload), bytes(salt)), pos
        for sib in proof.siblings[i * depth : (i + 1) * depth]:
            h = fresh_hash(MERKLE_NODE, h + sib) if p & 1 == 0 else fresh_hash(MERKLE_NODE, sib + h)
            p >>= 1
        if h != cap[p]:
            raise Merkle(f"column {i} at position {pos} does not reach cap entry {p}")
    return positions
