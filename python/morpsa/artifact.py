"""MORPSA20 / MORPSC20 decoder and validator, per
docs/verifier-artifact-format.md.

**The mode is the magic** (section 2): MORPSA20 is a tape-only artifact's
or a padded level's, MORPSC20 a clear level's (docs/zk-pads.md section
9.1). `_tape` reads the magic into one `Mode` value -- `PADS` or
`PADS_CLEAR` -- which the artifact carries as `mode` and every
mode-dependent rule reads: the proof file's salt (proof.py). Any other magic is refused, MORPSA11 to
MORPSA19 and MORPSC12 to MORPSC19 by name as retired formats.

**One grammar** (sections 2-4): a header of totals (`perms` read and not
checked here), a constant pool, and the nodes, among them the reads (kinds
16 and 17, padded reads of kind 0 and clear of kind 6). Under either magic a
kind-3 node is an element already read, as read. Node kinds 8 (a committed
cell), 14 and 17 (the true value `Truth(t)` of an element a kind-0 read
reads) are a source tape's: a tape with relations refuses them and counts
no z cells. Node kinds 5 (the binary sum), 10 and 11 (row atoms) and 12 (a
pad atom) are retired, refused under every magic. A sum and a product by a
constant are one linear node (kind 15); a product has two distinct
operands, neither a constant: a square is kind 9, and a tower of squares
may be one kind-13 node. A level's level part
(`_pads_level`) is its groups (L16), its application (`lg_rows`, `lg_t`,
`hashes`, section 10.5), the walk's facts (section 10.6, L14) and the
geometry record, which only a setup reads.

Decoding validates: everything sections 2-6 of the spec mark MUST is
checked here, so what comes back the interpreter executes without
re-checking structure. Node kinds decode to tuples:

    ("const", v) ("input", i) ("challenge", j) ("msg", t)
    ("leaf", call, out) ("lin", ((x, c), ...)) ("mul", a, b) ("z", k)
    ("sq", a) ("frob", a, k) ("truth", t)

arguments to ("node", id) or ("span", call, lo, hi). `events` is the
schedule the node order states (section 4): ("read", tag, arity) and
("read_clear", tag, arity) for the reads, ("squeeze",). A call is
(id, param list, args, outs, matrix) with matrix an index into the matrix
table or None (the wire sentinel 0xFFFFFFFF). The declared table -- the
deferred matrices' content hashes -- is `deferred`. A relation is (const
node, [(slot, coef node)]), slots ascending (rules R1 to R3; R4 is the
refusal of kinds 8 and 14). The query-set section (section 3.1) decodes
to `query_sets`, query.QuerySet records (`_query_sets`), admitted by
`_admit` and run by query.py.

**Two results** (section 15). `decode` returns an `Artifact` for a tape
that reads no Cap, and a `LevelArtifact` -- the Artifact plus a `level`
-- for one that does (section 10, "Presence"; rule L1), its `hash` over
all the bytes either way. The level part decodes to a `Level`
(`_pads_level`): the arity, the application, and `opening`, the opening record of
docs/proof-format.md section 3.4 the tape's query set states (what
proof.py sizes a trailer from, `opening_of`).

**The rules checked here** are the level part's: L1, L9, L11 (the row
half's param, `row_pieces`) and L13 (the application, `application`),
each refusal an ArtifactError
whose `rule` names it, and L10 but its matrix's content hash, which the
decider resolves by that hash.
"""

import bisect
from collections import namedtuple

from .sponge import Transcript, is_protocol_tag  # the range check mirrors morps_core::channel::Tag::is_protocol_tag

HASH_LABEL = b"morps-artifact-hash"
NO_MATRIX = 0xFFFFFFFF

# Magics of earlier series, refused by name.
RETIRED = (b"MORPSA11", b"MORPSA12", b"MORPSC12", b"MORPSA13", b"MORPSC13", b"MORPSA14", b"MORPSC14", b"MORPSA15", b"MORPSC15", b"MORPSA16", b"MORPSC16", b"MORPSA17", b"MORPSC17", b"MORPSA18", b"MORPSC18", b"MORPSA19", b"MORPSC19")

# The node kinds the header counts, in its order (section 2.1).
KINDS = (0, 1, 2, 3, 4, 6, 8, 9, 13, 14, 15, 16, 17, 18, 19)

# The largest exponent of a kind-13 node, 2^127.
MAX_FROB = 127

# The opening's message kinds (morps_pcs::msg), which the level part's
# rules and the decider read.
TAG_UBAR = 0x31
TAG_POW_NONCE = 0x32
TAG_CAP = 0x33
TAG_FOLD_NONCE = 0x34


class Mode:
    """An artifact's mode, read from its magic (morps_artifact::mode::PadMode
    and the PCS mode under it, morps_pcs::mode::Mode): what the format
    rules ask of it.

    - `magic`: the artifact's first eight bytes.
    - `salt_bytes`: a proof file column's salt (16 Hiding, 0 Plain).
    """

    def __repr__(self):
        return self.name


class _Pads(Mode):
    """MORPSA20: a tape-only artifact, or a level with one pad per element
    the IOP sends, opened over the hiding PCS (docs/zk-pads.md). Its group
    mode word is 0."""

    name, magic, salt_bytes, word = "pads", b"MORPSA20", 16, 0


class _PadsClear(Mode):
    """MORPSC20: the padded level's schedule at zero pads, nothing placed
    but the block, opened over the plain PCS (docs/zk-pads.md section 8).
    Its group mode word is 1."""

    name, magic, salt_bytes, word = "pads-clear", b"MORPSC20", 0, 1


PADS, PADS_CLEAR = _Pads(), _PadsClear()
MODES = {m.magic: m for m in (PADS, PADS_CLEAR)}


class ArtifactError(Exception):
    """A refused artifact; `rule` names the level part's rule of section
    11 that refused it ("P1", "L1" ... "L9", or "Truncated"), None for the tape
    part's."""

    def __init__(self, msg, rule=None):
        super().__init__(msg)
        self.rule = rule


class Artifact:
    def __init__(self, mode, counters, events, nodes, calls, checks, relations, outputs, matrices, deferred, query_sets, hash_):
        self.mode = mode  # PADS or PADS_CLEAR, from the magic
        (self.msgs, self.challenges, self.inputs, self.z_cells) = counters
        self.events = events
        self.nodes = nodes
        self.calls = calls  # (id, param list, args, outs, matrix or None)
        self.checks = checks
        self.relations = relations  # (const node, [(slot, coef node)])
        self.outputs = outputs
        self.matrices = matrices
        self.deferred = deferred
        self.query_sets = query_sets  # section 3.1's records (_query_sets)
        self.hash = hash_


def hash_bytes(data: bytes) -> bytes:
    """H(A), spec section 8 (morps_core::artifact::hash): the transcript
    under its own label, the label and the payload one call, its first
    32-byte squeeze -- SHA3-256 of the bytes that call frames
    (docs/hash-function.md section 4)."""
    t = Transcript(HASH_LABEL)
    t.absorb_bytes(data)
    return t.squeeze_raw(32)


class _Rdr:
    def __init__(self, b: bytes):
        self.b, self.pos = b, 0

    def take(self, n: int) -> bytes:
        if self.pos + n > len(self.b):
            raise ArtifactError("truncated", "Truncated" if getattr(self, "level", False) else None)
        s = self.b[self.pos : self.pos + n]
        self.pos += n
        return s

    def u8(self) -> int:
        return self.take(1)[0]

    def u16(self) -> int:
        return int.from_bytes(self.take(2), "little")

    def u32(self) -> int:
        return int.from_bytes(self.take(4), "little")

    def f128(self) -> int:
        return int.from_bytes(self.take(16), "little")

    def varint(self) -> int:
        """A LEB128 u32 of at most five bytes, one spelling a value
        (section 4, kind 15)."""
        v = 0
        for k in range(5):
            b = self.u8()
            v |= (b & 0x7F) << (7 * k)
            if b & 0x80 == 0:
                if (k > 0 and b == 0) or v >= 1 << 32:
                    raise ArtifactError("an overlong varint")
                return v
        raise ArtifactError("an overlong varint")


def decode(data: bytes):
    """Decode and validate: an Artifact for a tape that reads no Cap, a
    LevelArtifact for one that does (L1)."""
    r = _Rdr(data)
    art = _tape(r, data)
    if not reads_cap(art.events):
        _ensure(art.mode is PADS, "L1", "a MORPSC20 tape reads no Cap: that magic is a level's")
        if r.pos != len(data):
            raise ArtifactError("trailing bytes")
        return art
    return LevelArtifact(art, _pads_level(r, art, data))


def reads_cap(events) -> bool:
    """Whether a tape is a level's: it reads a Cap message (section 10,
    "Presence")."""
    return any(e[0] in READS and e[1] == TAG_CAP for e in events)


# The read events, each claiming `arity` message slots.
READS = ("read", "read_clear")


def decode_tape(data: bytes):
    """The tape part of an artifact: (Artifact, where the tape part
    ends)."""
    r = _Rdr(data)
    return _tape(r, data), r.pos


def _tape(r, data) -> Artifact:
    """The tape part (sections 2-6), up to the end of the query sets, under
    the magics of MODES."""
    magic = r.take(8)
    if magic in RETIRED:
        raise ArtifactError(f"{magic.decode()} is a retired format")
    mode = MODES.get(magic)
    if mode is None:
        raise ArtifactError("bad magic or version")
    h = [r.u32() for _ in range(33)]
    msgs, challenges, inputs, z_cells, _perms, n_consts = h[:6]
    kinds = dict(zip(KINDS, h[6:21]))
    (n_terms, n_calls, n_params, n_args, n_checks, n_rows, n_row_terms, n_outputs, n_matrices, n_deferred, n_query_sets, n_roots) = h[21:]
    n_nodes = sum(kinds.values())
    least = [(n_nodes, 4), (n_terms, 1), (n_consts, 16), (n_calls, 20), (n_params, 16), (n_args, 5), (n_checks, 4), (n_rows, 8), (n_row_terms, 8), (n_outputs, 4), (n_matrices, 32), (n_deferred, 32), (n_query_sets, 30)]
    if sum(n * s for n, s in least) > len(data) - r.pos:
        raise ArtifactError("the header's totals exceed the bytes")
    # A tape with relations is no source tape: it names no committed cell.
    if n_rows > 0 and z_cells != 0:
        raise ArtifactError("a tape with relations counts no z cells")

    matrices = [r.take(32) for _ in range(n_matrices)]
    deferred = [r.take(32) for _ in range(n_deferred)]
    pool = [r.f128() for _ in range(n_consts)]
    if any(a >= b for a, b in zip(pool, pool[1:])):
        raise ArtifactError("the constant pool does not ascend")

    def const(i):
        if i >= n_consts:
            raise ArtifactError(f"constant {i} past the pool")
        return pool[i]

    # The reads are node records (section 3): each read at its node, each
    # squeeze at its challenge's, in id order.
    events, next_t, next_j = [], 0, 0
    padded_elems = set()  # the elements a kind-0 read reads: what a true value or a relation's slot may name
    seen = dict.fromkeys(KINDS, 0)
    nodes, leaf_refs, terms_seen = [], [], 0
    for i in range(n_nodes):
        k = r.u8()

        def earlier(a):
            if a >= i:
                raise ArtifactError("node references a later node")
            return a

        if k == 0:
            nodes.append(("const", const(r.u32())))
        elif k == 1:
            x = r.u32()
            if x >= inputs:
                raise ArtifactError(f"input {x} out of range")
            nodes.append(("input", x))
        elif k == 2:
            x = r.u32()
            if x >= challenges:
                raise ArtifactError(f"challenge {x} out of range")
            if x > next_j:
                raise ArtifactError(f"challenge {x} is numbered before challenge {next_j}")
            if x == next_j:
                next_j += 1
                events.append(("squeeze",))
            nodes.append(("challenge", x))
        elif k in (14, 17) and n_rows > 0:
            raise ArtifactError(f"node kind {k} (a true value) on a tape with relations")
        elif k in (3, 14):
            x = r.u32()
            if x >= next_t:
                raise ArtifactError(f"element {x} is named before its read")
            if k == 14 and x not in padded_elems:
                raise ArtifactError(f"true value names element {x}, which no kind-0 read reads")
            nodes.append(("msg" if k == 3 else "truth", x))
        elif k in (16, 17):
            rk, tag, arity = r.u8(), r.u8(), r.u8()
            if not is_protocol_tag(tag):
                raise ArtifactError(f"tag {tag:#04x} outside the registry")
            if not (1 <= arity <= 8):
                raise ArtifactError(f"arity {arity} out of range")
            if rk not in (0, 6):
                raise ArtifactError(f"unknown read kind {rk}")
            if rk == 6 and k == 17:
                raise ArtifactError("a true value of an unpadded read")
            t = next_t
            next_t += arity
            if next_t > msgs:
                raise ArtifactError("the reads claim more elements than the message counter")
            if rk == 0:
                padded_elems.update(range(t, next_t))
            events.append(("read" if rk == 0 else "read_clear", tag, arity))
            nodes.append(("msg" if k == 16 else "truth", t))
        elif k == 4:
            call, out = r.u32(), r.u32()
            if call >= n_calls:
                raise ArtifactError(f"leaf ref to call {call} out of range")
            leaf_refs.append((call, out))
            nodes.append(("leaf", call, out))
        elif k == 5:
            raise ArtifactError("node kind 5 (the binary sum) is retired: a sum is kind 15")
        elif k in (6, 18):  # 18: a committed product, read as 6
            a, b = earlier(r.u32()), earlier(r.u32())
            if a == b:
                raise ArtifactError("a product of a node with itself (a square is kind 9)")
            if nodes[a][0] == "const" or nodes[b][0] == "const":
                raise ArtifactError("a product by a constant (a scaling is kind 15)")
            nodes.append(("mul", a, b))
        elif k == 8 and n_rows > 0:
            raise ArtifactError("node kind 8 (a committed cell) on a tape with relations")
        elif k == 8:
            x = r.u32()
            if x >= z_cells:
                raise ArtifactError(f"z cell {x} out of range")
            nodes.append(("z", x))
        elif k == 9:
            nodes.append(("sq", earlier(r.u32())))
        elif k in (10, 11):
            raise ArtifactError(f"node kind {k} (a row atom) is retired")
        elif k == 12:
            raise ArtifactError("node kind 12 (a pad atom) is retired")
        elif k == 13:
            a, e = earlier(r.u32()), r.u32()
            if not (2 <= e <= MAX_FROB):
                raise ArtifactError(f"a Frobenius power 2^{e}, outside 2..=127")
            nodes.append(("frob", a, e))
        elif k in (15, 19):  # 19: a committed linear node, read as 15
            units, weighted = r.varint(), r.varint()
            if units + weighted == 0:
                raise ArtifactError("a linear node of no term")
            terms_seen += units + weighted
            if terms_seen > n_terms:
                raise ArtifactError("header total n_terms disagrees with the records")
            if units and 1 not in pool[:2]:
                raise ArtifactError("a unit run with no one in the pool")
            runs = ([], [])
            for j in range(units + weighted):
                d = r.varint()
                if d > i - 1:
                    raise ArtifactError("node references a later node")
                x, run = i - 1 - d, runs[j >= units]
                if j >= units:
                    c = const(r.varint())
                    if c in (0, 1):
                        raise ArtifactError("a weighted linear term of coefficient zero or one")
                else:
                    c = 1
                if run and run[-1][0] >= x:
                    raise ArtifactError("a linear node's operands do not ascend")
                run.append((x, c))
            if {x for x, _ in runs[0]} & {x for x, _ in runs[1]}:
                raise ArtifactError("a linear node names an operand twice")
            nodes.append(("lin", tuple(runs[0] + runs[1])))
        else:
            raise ArtifactError(f"unknown node kind {k}")
        seen[k] += 1
        if seen[k] > kinds[k]:
            raise ArtifactError(f"header total of kind {k} disagrees with the records")
    if seen != kinds:
        raise ArtifactError("header total of a node kind disagrees with the records")
    if terms_seen != n_terms:
        raise ArtifactError("header total n_terms disagrees with the records")
    if next_t != msgs:
        raise ArtifactError("the message counter disagrees with the reads")

    # Whether a node reaches a committed cell or a true value, which no call reads.
    hidden = []
    for n in nodes:
        hidden.append(n[0] in ("z", "truth") or any(hidden[j] for j in operands(n)))
    calls, params_seen, args_seen = [], 0, 0
    for idx in range(n_calls):
        id_len = r.u32()
        cid = r.take(id_len).decode("utf-8")
        n_param = r.u32()
        params_seen += n_param
        if params_seen > n_params:
            raise ArtifactError("header total n_params disagrees with the records")
        param = [r.f128() for _ in range(n_param)]
        n_arg = r.u32()
        args_seen += n_arg
        if args_seen > n_args:
            raise ArtifactError("header total n_args disagrees with the records")
        args = []
        for _ in range(n_arg):
            k = r.u8()
            if k == 0:
                n = r.u32()
                if n >= n_nodes:
                    raise ArtifactError(f"node {n} out of range")
                if hidden[n]:
                    raise ArtifactError(f"call {idx} reads node {n}, which reaches a committed cell or a true value")
                args.append(("node", n))
            elif k == 1:
                call, lo, hi = r.u32(), r.u32(), r.u32()
                if call >= idx:
                    raise ArtifactError(f"span in call {idx} references call {call}")
                if lo >= hi or hi > calls[call][3]:
                    raise ArtifactError(f"span {call}.{lo}..{hi} out of range")
                args.append(("span", call, lo, hi))
            else:
                raise ArtifactError(f"unknown argument kind {k}")
        outs = r.u32()
        ref = r.u32()
        if ref == NO_MATRIX:
            matrix = None
        elif ref < n_matrices:
            matrix = ref
        else:
            raise ArtifactError(f"call {idx} references matrix {ref}, table has {n_matrices}")
        calls.append((cid, param, args, outs, matrix))
    if (params_seen, args_seen) != (n_params, n_args):
        raise ArtifactError("header total n_params or n_args disagrees with the records")

    for call, out in leaf_refs:
        if out >= calls[call][3]:
            raise ArtifactError(f"leaf output {call}.{out} out of range")

    def node_at(n, what):
        if n >= n_nodes:
            raise ArtifactError(f"{what} node {n} out of range")
        return n

    checks = [node_at(r.u32(), "check") for _ in range(n_checks)]
    relations, row_terms_seen = [], 0
    for j in range(n_rows):
        constant = node_at(r.u32(), "relation")
        terms = []
        n_t = r.u32()
        row_terms_seen += n_t
        if row_terms_seen > n_row_terms:
            raise ArtifactError("header total n_row_terms disagrees with the records")
        for _ in range(n_t):
            slot, coef = r.u32(), node_at(r.u32(), "relation")
            if terms and terms[-1][0] >= slot:
                raise ArtifactError(f"relation {j}'s slots do not ascend")
            if slot not in padded_elems:
                raise ArtifactError(f"relation {j} names the pad of element {slot}, which no kind-0 read reads")
            terms.append((slot, coef))
        relations.append((constant, terms))
    if row_terms_seen != n_row_terms:
        raise ArtifactError("header total n_row_terms disagrees with the records")
    outputs = []
    for _ in range(n_outputs):
        n = r.u32()
        if n >= n_nodes:
            raise ArtifactError(f"output node {n} out of range")
        outputs.append(n)
    query_sets = _query_sets(r, n_query_sets, msgs, challenges, n_matrices)
    if next_j != challenges:
        raise ArtifactError("a challenge has no node: the schedule is not the nodes'")
    roots = len(events) + n_rows + n_row_terms + sum(1 for c in calls for a in c[2] if a[0] == "node") + n_checks + n_outputs
    if roots != n_roots:
        raise ArtifactError("header total n_roots disagrees with the records")
    art = Artifact(
        mode, (msgs, challenges, inputs, z_cells), events, nodes, calls, checks, relations, outputs,
        matrices, deferred, query_sets, hash_bytes(data),
    )
    _admit(art)
    return art


def operands(n):
    """A decoded node's operands: a product's two, a linear node's terms',
    a square's or a Frobenius power's one, an atom's none."""
    if n[0] == "lin":
        return [x for x, _ in n[1]]
    return n[1:3] if n[0] == "mul" else n[1:2] if n[0] in ("sq", "frob") else ()


def _query_sets(r, n, msgs, challenges, n_matrices):
    """The query-set section (section 2; morps_core::artifact's
    decode_query_sets): the header's `n` sets, each set's runs within the
    tape's counters, its point challenges, its matrix in the table, its
    target kind 0."""
    from .query import QuerySet

    out = []
    for i in range(n):

        def run(count, what):
            start, n = r.u32(), r.u32()
            if start + n > count:
                raise ArtifactError(f"query set {i} reads {what} {start}.. past the {count} the tape has")
            return range(start, start + n)

        root, queries = run(msgs, "elements"), run(challenges, "challenges")
        log_domain, grind, rows, salted = r.u8(), r.u8(), r.u32(), r.u8()
        if salted > 1:
            raise ArtifactError(f"query set {i}'s salt flag is {salted}")
        point = [r.u32() for _ in range(r.u8())]
        if any(c >= challenges for c in point):
            raise ArtifactError(f"query set {i}'s point reads a challenge past the {challenges} the tape has")
        fold_grind, kind = r.u8(), r.u8()
        if kind != 0:
            raise ArtifactError(f"query set {i}'s target is of unknown kind {kind}")
        matrix = r.u32()
        if matrix >= n_matrices:
            raise ArtifactError(f"query set {i} references matrix {matrix}, table has {n_matrices}")
        out.append(QuerySet(root, queries, log_domain, grind, rows, salted == 1, point, fold_grind, matrix, run(msgs, "elements")))
    return out


def _admit(art):
    """The query-set rules (section 3.1; morps_core::query::admit): each
    set's shape and placed nonces; no read between its query squeezes (Q1);
    its root and message read before its first query squeeze, its point
    squeezed before it and after the root (Q2); none of its query
    challenges a field value a node, a call or a root reads (Q3); no point
    challenge's grind successor a query or a point challenge (D)."""
    from . import query

    if not art.query_sets:
        return
    nodes, before = art.nodes, query.before(art.events)
    named = set(art.checks) | set(art.outputs) | {n for _, ts in art.relations for _, n in ts}
    named |= {c for c, _ in art.relations} | {a[1] for c in art.calls for a in c[2] if a[0] == "node"}
    named |= {j for n in nodes for j in operands(n)}
    used = {n[1] for i, n in enumerate(nodes) if n[0] == "challenge" and i in named}
    for k, s in enumerate(art.query_sets):

        def fail(rule, what):
            raise ArtifactError(f"{rule}: query set {k}: {what}")

        if query.shape(len(s.queries), s.log_domain, len(s.root), s.rows, len(s.point), (s.grind, s.fold_grind)) is None:
            fail("query set", "shape")
        if query.nonces(s, before) is None:
            fail("query set", "a nonce no element is read before")
        first = before[s.queries.start]
        if before[s.queries.stop - 1] != first:
            fail("Q1 one message", "a read lies between its squeezes")
        if s.root.stop > first or s.message.stop > first:
            fail("Q2 messages first", "its root or its message is read after its first query squeeze")
        if any(c >= s.queries.start or before[c] < s.root.stop for c in s.point):
            fail("Q2 messages first", "a point challenge is squeezed after its first query or before its root is read")
        if any(c in used for c in s.queries):
            fail("Q3 no field use", "a query challenge is a node")
        if s.fold_grind and any(c + 1 >= s.queries.start or c + 1 in s.point for c in s.point):
            fail("D distinct", "a point challenge's grind successor is a query or a point challenge")


# ------------------------------------------------------------ the level part


class Opening(namedtuple("Opening", "n_rows log_domain n_queries grind_bits fold_grind_bits")):
    """The opening record O (docs/proof-format.md section 3.4) as the
    tape's query set states it (morps_artifact::security::OpeningDims::of_set): a
    column's symbols, the codeword's log2, the queries, the grinds."""

    def payload_bytes(self) -> int:
        """One column's leaf payload: sixteen bytes a row."""
        return 16 * self.n_rows


# The message kinds L10 reads (morps_core::channel::Tag).
TAG_ROUND_PAIR, TAG_POW_NONCE, TAG_FOLD_NONCE = 0x0C, 0x32, 0x34


def opening_of(art):
    """**L10, the query set is the tape's** (section 11; the mirror of
    morps_artifact's check_query_set and OpeningDims::of_set), and O read
    off it: one set; its root the Cap reads, its message the UBar reads,
    its leaves salted exactly under a hiding mode, its point the row
    rounds' alpha; its PowNonce the one clear PowNonce read, the tape's
    last, its fold nonces every FoldNonce read. Rust also ties its matrix to
    pcs.encode by content hash, which needs the encoder's file: Python's
    decider resolves it by that hash."""
    from . import query

    ev = art.events

    def fail(msg):
        _fail("L10", f"the query set: {msg}")

    if len(art.query_sets) != 1:
        fail(f"{len(art.query_sets)} sets, and an opening is one")
    (q,) = art.query_sets
    elem = squeezes = 0
    pair, row, rounds, nonces, fold_nonces, last = False, [], [], [], [], None
    for e in ev:
        if e[0] in READS:
            _, tag_, arity = e
            if tag_ == TAG_UBAR:
                row += range(elem, elem + arity)
            if tag_ == TAG_POW_NONCE:
                nonces.append((elem, e == ("read_clear", tag_, 1)))
            if tag_ == TAG_FOLD_NONCE:
                fold_nonces += range(elem, elem + arity)
            last = tag_
            elem += arity
            pair = (e[0] == "read_clear" and tag_ == TAG_ROUND_PAIR) or (pair and tag_ == TAG_FOLD_NONCE)
        elif e == ("squeeze",):
            if pair:
                rounds.append(squeezes)
            pair, squeezes = False, squeezes + 1
    cap_len = sum(1 for e in ev if e[0] in READS and e[1] == TAG_CAP)
    _ensure(q.root == range(0, 2 * cap_len), "L10", f"the query set: its root is elements {q.root}, the Cap reads are 0..{2 * cap_len}")
    _ensure(list(q.message) == row, "L10", f"the query set: its message is elements {q.message}, which are not the UBar reads")
    _ensure(q.salted == (art.mode.salt_bytes > 0), "L10", f"the query set: leaves salted {q.salted}, the mode's are not")
    alphas = list(reversed(q.point))
    _ensure(rounds[: len(alphas)] == alphas, "L10", f"the query set: its point is challenges {q.point}, not the row rounds' alpha")
    pow_, folds = query.nonces(q, query.before(ev))
    ok = nonces == [(pow_, True)] and last == TAG_POW_NONCE
    _ensure(ok, "L10", f"the query set: the PowNonce reads {nonces} are not one clear read, the tape's last, at its nonce {pow_}")
    _ensure(folds == fold_nonces, "L10", f"the query set: its fold nonces {folds} are not the FoldNonce reads {fold_nonces}")
    return Opening(q.rows, q.log_domain, len(q.queries), q.grind, q.fold_grind)


def system_hash(art):
    """level.system's content hash (morps_artifact::artifact::Content::system_hash):
    the matrix of the call before level.coeff_mle, or None."""
    k = next((i for i, c in enumerate(art.calls) if c[0] == "level.coeff_mle"), None)
    if not k:
        return None
    m = art.calls[k - 1][4]
    return None if m is None else art.matrices[m]


class Level:
    """A level part, decoded (section 10)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


class LevelArtifact(Artifact):
    """A level's artifact: the Artifact of its tape part, plus `level`,
    its hash over all of its bytes."""

    def __init__(self, art, level):
        self.__dict__.update(art.__dict__)
        self.level = level


def _fail(rule, msg):
    raise ArtifactError(msg, rule)


def _ensure(cond, rule, msg):
    if not cond:
        _fail(rule, msg)


def _log2_ceil(n: int) -> int:
    return max(0, (n - 1).bit_length())


def _pads_level(r, art, data) -> Level:
    """A level's level part after its tape part (the mirror of
    morps_artifact::artifact::Artifact::decode, in its order): L1 on the Cap
    reads, L10 on the query half (`opening_of`), L11 on the row half's
    params, the groups (L16), the application (L13), the walk (L14), the geometry record -- seven
    u32 and 2^b u16, which only a setup reads, skipped -- each running out
    Truncated, and the end (L9)."""
    r.level = True
    cap_len = sum(1 for e in art.events if e[0] in READS and e[1] == TAG_CAP)
    _ensure(cap_len & (cap_len - 1) == 0, "L1", f"{cap_len} Cap reads, not a power of two")
    _ensure(
        len(art.events) >= cap_len and all(e == ("read_clear", TAG_CAP, 2) for e in art.events[:cap_len]),
        "L1",
        "the Cap reads are not the tape's first events, clear, of arity 2",
    )
    opening = opening_of(art)
    _l11(art)
    groups = _groups(r)
    app = application(r.u32(), r.u32(), r.u32())
    walk = _walk(r, art)
    geometry = [r.u32() for _ in range(7)]
    _ensure(geometry[4] <= 7, "Truncated", f"a pattern of 2^{geometry[4]} entries")
    for _ in range(1 << geometry[4]):
        r.u16()
    _ensure(r.pos == len(data), "L9", f"{len(data) - r.pos} bytes after the level part")
    return Level(groups=groups, arity=sum(g.arity for g in groups), application=app, walk=walk, opening=opening)


# A level's group (section 10): its children's role, arity, mode word and
# capacity. ROLE_NONE is a stand-in group's.
Group = namedtuple("Group", "role arity mode capacity")
ROLE_NONE = 0xFFFFFFFF


def _groups(r):
    """The groups (section 10), L16: each of at least one child, its mode a
    mode, its role NONE exactly when its capacity is zero."""
    n = r.u32()
    _ensure(16 * n <= len(r.b) - r.pos, "Truncated", "the groups run past the bytes")
    out = []
    for g in range(n):
        role, arity, mode, capacity = r.u32(), r.u32(), r.u32(), r.u32()
        _ensure(mode in (PADS.word, PADS_CLEAR.word), "L16", f"group {g}'s mode {mode} is no mode")
        _ensure(arity >= 1, "L16", f"group {g} of no child")
        _ensure((role == ROLE_NONE) == (capacity == 0), "L16", f"group {g}: role {role} at a capacity of {capacity}")
        out.append(Group(role, arity, mode, capacity))
    return out


Walk = namedtuple("Walk", "eval_slot block_slots")


def _walk(r, art):
    """The walk's facts (section 10.6), L14: every slot an element a kind-0
    read reads, none twice."""
    eval_slot, n = r.u32(), r.u32()
    _ensure(4 * n <= len(r.b) - r.pos, "Truncated", "the walk's block slots run past the bytes")
    slots = [r.u32() for _ in range(n)]
    padded, t = set(), 0
    for e in art.events:
        if e[0] in READS:
            if e[0] == "read":
                padded.update(range(t, t + e[2]))
            t += e[2]
    for s in [eval_slot] + slots:
        _ensure(s in padded, "L14", f"the walk names element {s}, which no kind-0 read reads")
    _ensure(len(set([eval_slot] + slots)) == n + 1, "L14", "the walk names an element twice")
    return Walk(eval_slot, slots)


Application = namedtuple("Application", "lg_rows lg_t hashes")


def application(lg_rows, lg_t, hashes):
    """L13 on the application record (section 10.5,
    morps_artifact::artifact::Application): all zero for none, its one
    encoding, or a power of two of at least 4 hashes with lg_t <= 6 and
    lg_rows + lg_t < 31."""
    app = Application(lg_rows, lg_t, hashes)
    ok = app == (0, 0, 0) if hashes == 0 else hashes & (hashes - 1) == 0 and hashes >= 4 and lg_t <= 6 and lg_rows + lg_t < 31
    _ensure(ok, "L13", f"the application {tuple(app)}: not none, nor a power of two of at least 4 hashes with a block of u32 rows and a one-lane selector")
    return app


def _n_inputs(args):
    return sum(1 if a[0] == "node" else a[3] - a[2] for a in args)


def row_pieces(param, n_row):
    """L11 on `pcs.row_mle`'s param (morps_artifact::leaf::row_pieces): nu_c then
    (col, elem, len) pieces, ascending and disjoint in their columns, each
    nonempty and inside a row of n_row elements, nu_c = ceil(log2 end) of
    the last one's end. Returns nu_c."""
    _ensure(len(param) % 3 == 1 and all(x < 1 << 40 for x in param), "L11", "pcs.row_mle's param: not nu_c then (col, elem, len) triples")
    end = 0
    for i in range(1, len(param), 3):
        col, elem, n = param[i : i + 3]
        _ensure(n > 0 and elem + n <= n_row and col >= end, "L11", "pcs.row_mle's param: a piece empty, past the row, or not after the one before")
        end = col + n
    _ensure(end > 0 and param[0] == _log2_ceil(end), "L11", "pcs.row_mle's param: nu_c is not the cube the pieces end in")
    return param[0]


def _l11(art):
    """L11, the row half's params (morps_artifact::artifact's check_row_half):
    one pcs.row_mle call over the UBar reads' row, xi its nu_c inputs; no
    slot named by two relations."""
    calls = lambda cid: [c for c in art.calls if c[0] == cid]  # noqa: E731
    n_row = sum(e[2] for e in art.events if e[0] in READS and e[1] == TAG_UBAR)
    rows = calls("pcs.row_mle")
    _ensure(len(rows) == 1, "L11", "a level makes one pcs.row_mle call")
    _ensure(_n_inputs(rows[0][2]) == row_pieces(rows[0][1], n_row), "L11", "pcs.row_mle's point is not its nu_c coordinates")
    slots = [s for _, t in art.relations for s, _ in t]
    _ensure(len(set(slots)) == len(slots), "L11", "two relations name one slot")

