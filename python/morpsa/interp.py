"""The artifact interpreter, per docs/verifier-artifact-format.md
section 9.

One pass over the nodes in id order, which is the schedule: a read's
first element reads its message from the proof and absorbs it, a challenge
is squeezed, an operation is computed from earlier nodes, a call is made at
its first output (the rest after); then the query sets in order. Reject unless
every check is zero; return the outputs.

A tape-only deciding run (`run`) also decides each relation's constant as a
check, its terms not read: every pad is zero on a tape no opening
discharges. A committed cell ("z" node) or a true value ("truth" node) has no
value in any interpretation: a run refuses a tape that names one. A level
run (`run_level`) decides nothing and evaluates the relations as ordinary
values, for the caller. Its inputs are the public
item the transcript absorbed (public_inputs), never other caller data. The
query sets (query.py) run over the `Queries` the caller hands in: the
proof's advice and the codes the sets name.
"""

from . import f128
from .artifact import READS, TAG_UBAR, operands
from .sponge import KEY_BYTES, Transcript, is_public_len, public_bytes


def public_elems(n_params):
    """A level's public elements at `n_params` parameters: the key's two,
    the parameters', then the state's (morps_core::channel::public_elems)."""
    return 2 + n_params + 2


class Reject(Exception):
    """Any rejection: schedule failure, leaf mismatch, failed check."""


class ListReplay:
    """A proof as its read stream: (tag, [values]) in schedule order,
    plus whether unread material would remain (the write-side of the
    exhaustion rule)."""

    def __init__(self, reads, trailing=False):
        self.reads = reads
        self.pos = 0
        self.trailing = trailing

    def get(self, tag, arity):
        if self.pos >= len(self.reads):
            return None
        t, vals = self.reads[self.pos]
        if t != tag or len(vals) != arity:
            return None
        self.pos += 1
        return vals

    def exhausted(self):
        return self.pos == len(self.reads) and not self.trailing


class Queries:
    """What a tape's query sets read beside the stream (morps_core::interp::
    Queries): `advice`, with `open(positions, rows, salted, levels)` and
    `done()`, and `code(hash)`, the matrix a set names by content hash (its
    num_rows, num_cols and code_at, cart.Matrix)."""

    def __init__(self, advice, code):
        self.advice, self.code = advice, code


class _NoAdvice:
    """No advice: what a tape that opens nothing reads."""

    def open(self, positions, rows, salted, levels):
        raise Reject("proof exhausted reading advice")

    def done(self):
        return True


def _no_code(h):
    raise Setup(f"no matrix supplied for a query set's {h[:2].hex()}..")


NO_QUERIES = Queries(_NoAdvice(), _no_code)


def _operands(n):
    """The node ids a decoded node reads (artifact.operands)."""
    return operands(n)


class _Run:
    """Every node's value, by id (`vals`), and each call's outputs
    (`outs`): one pass in id order, each value written once, a read's first
    element reading and absorbing its message and a challenge squeezed
    (morps_core::interp's walk)."""

    def __init__(self, art, leaves, inputs, transcript, replay):
        self.art, self.leaves, self.msgs, self.chs = art, leaves, [], []
        self.outs = [None] * len(art.calls)
        reads = iter([e for e in art.events if e[0] in READS])
        msgs, chs = self.msgs, self.chs
        vals = self.vals = []
        for n in art.nodes:
            k = n[0]
            if k == "const":
                v = n[1]
            elif k == "input":
                v = inputs[n[1]]
            elif k == "challenge":
                if n[1] == len(chs):
                    chs.append(transcript.challenge())
                v = chs[n[1]]
            elif k in ("msg", "truth"):
                if n[1] == len(msgs):
                    _, tag, arity = next(reads)
                    got = replay.get(tag, arity)
                    if got is None:
                        raise Reject(f"proof exhausted reading {tag:#04x}")
                    transcript.absorb_tagged(tag, got)
                    msgs.extend(got)
                # A true value is a placeholder: a run refuses a tape that names one.
                v = msgs[n[1]] if k == "msg" else 0
            elif k == "z":
                v = 0  # a placeholder: a run refuses a tape that names one
            elif k == "leaf":
                v = self.call(n[1])[n[2]]
            elif k == "sq":
                v = f128.mul(vals[n[1]], vals[n[1]])
            elif k == "frob":
                v = vals[n[1]]
                for _ in range(n[2]):
                    v = f128.mul(v, v)
            elif k == "lin":
                v = 0
                for x, c in n[1]:
                    v ^= vals[x] if c == 1 else f128.mul(c, vals[x])
            else:
                v = f128.mul(vals[n[1]], vals[n[2]])
            vals.append(v)
        for c in range(len(art.calls)):
            self.call(c)

    def call(self, c):
        """Call c's outputs, made once, its spans' calls first: every node
        argument numbered before them."""
        if self.outs[c] is None:
            cid, param, args, n_out, _matrix = self.art.calls[c]
            ins = []
            for a in args:
                if a[0] == "node":
                    if a[1] >= len(self.vals):
                        raise Reject(f"call {c} reads node {a[1]}, numbered after its output")
                    ins.append(self.vals[a[1]])
                else:
                    ins.extend(self.call(a[1])[a[2] : a[3]])
            leaf = self.leaves[c]
            if leaf.id != cid:
                raise Reject(f"call {c} is {cid}, {leaf.id} was supplied")
            if leaf.param != param:
                raise Reject(f"call {c} ({cid}) supplied with different parameters")
            got = leaf.eval(ins)
            if len(got) != n_out:
                raise Reject(f"leaf {cid} produced {len(got)} values, artifact records {n_out}")
            self.outs[c] = got
        return self.outs[c]

    def root(self, i):
        """Value of node i."""
        return self.vals[i]

    def relations(self):
        """The tape's relations at the run's values, as (constant, [(slot,
        coefficient)]), a vanished coefficient's term gone."""
        rows = []
        for const, terms in self.art.relations:
            coefs = ((s, self.root(c)) for s, c in terms)
            rows.append((self.root(const), [(s, c) for s, c in coefs if c != 0]))
        return rows


def _no_hidden(art):
    """Refuse a tape that names a committed cell or a true value."""
    for n in art.nodes:
        if n[0] in ("z", "truth"):
            raise Reject(f"{n[0]} node {n[1]} has no value in an interpretation")


def key_elements(key: bytes):
    """The key's two elements, 16 bytes each, little-endian
    (morps_core::channel::key_elements)."""
    assert len(key) == KEY_BYTES
    return [f128.from_bytes(key[:16]), f128.from_bytes(key[16:])]


def public_inputs(art, transcript: Transcript):
    """The inputs a deciding run of `art` takes on `transcript`
    (morps_core::interp::public_inputs): the public item its keyed
    constructor absorbed -- the key's two elements, the parameters', then
    the state's, zero where none was absorbed -- cut to the tape's input
    count. A value handed in beside the transcript is bound by nothing, so
    there is no other source (docs/transcript.md section 4.1). Raises Reject
    when the tape reads more inputs than the public item has elements."""
    params = transcript.params()
    public = key_elements(transcript.key()) + [f128.from_bytes(params[i : i + 16]) for i in range(0, len(params), 16)] + key_elements(transcript.state())
    if art.inputs > len(public):
        raise Reject(f"the tape reads {art.inputs} inputs, the public item has {len(public)} elements")
    return public[: art.inputs]


def run(art, leaves, inputs, transcript: Transcript, replay):
    """Returns the evaluated outputs, or raises Reject. `transcript` is
    the caller's, in the state the tape starts from: for a whole
    verifier, Transcript.keyed under the label and the verifier key (the
    artifact's hash). `inputs` must be public_inputs(art, transcript),
    as morps_core::interp::run requires."""
    _no_hidden(art)
    env = _walk(art, leaves, inputs, transcript, replay)
    for i, c in enumerate(art.checks + [const for const, _ in art.relations]):
        if env.root(c) != 0:
            raise Reject(f"tape: relation {i} does not hold")
    return [env.root(o) for o in art.outputs]


def run_level(art, leaves, inputs, transcript: Transcript, replay, queries=NO_QUERIES):
    """A level's tape against a proof (morps_core::interp::run_proof), the
    schedule replayed and nothing decided: returns (the relations at the
    run's values, the checks' values, the outputs)."""
    _no_hidden(art)
    env = _walk(art, leaves, inputs, transcript, replay, queries)
    return env.relations(), [env.root(c) for c in art.checks], [env.root(o) for o in art.outputs]


def _walk(art, leaves, inputs, transcript, replay, queries=NO_QUERIES):
    """The run: the nodes, the stream read as they reach it, then the
    query sets. Returns it."""
    if len(inputs) != art.inputs:
        raise Reject(f"{len(inputs)} inputs supplied, artifact names {art.inputs}")
    if list(inputs) != public_inputs(art, transcript):
        raise Reject("the inputs are not the public item the transcript absorbed")
    if len(leaves) != len(art.calls):
        raise Reject(f"{len(leaves)} leaves supplied, artifact records {len(art.calls)}")
    env = _Run(art, leaves, inputs, transcript, replay)
    if not replay.exhausted():
        raise Reject("proof has messages the protocol never read")
    from . import query

    before = query.before(art.events)
    for s in art.query_sets:
        query.check(s, env.msgs, env.chs, before, queries.advice, queries.code(art.matrices[s.matrix]))
    if not queries.advice.done():
        raise Reject("proof has messages the protocol never read")
    return env


# ------------------------------------------------------------ deciding a level
#
# The decider contract of docs/verifier-artifact-format.md section 9 and
# morps_decider::Decider: every call answered from the
# artifact, its files and the proof, with no statement object and no IO
# (morpsa.loader reads files and hands bytes in).


class UnknownArtifact(Reject):
    """A proof naming an artifact this decider did not admit."""


class KeyMismatch(Reject):
    """The proof's public item does not open with an admitted family's key
    (docs/family-key.md section 7.2, F7; morps_decider::Error::Key)."""

    rule = "Key"


class NotInFamily(Reject):
    """An artifact that is no role of its family (F4, F7)."""

    rule = "NotInFamily"


class RoleMismatch(Reject):
    """A proof of another role than the caller expects (F7)."""

    rule = "Role"


class FamilyError(Exception):
    """A family refused at admission: `rule` is "MissingRole" or
    "NotInFamily" (F4), "F5", "F6", "F8" or "F9" (morps_decider::Error::family_rule)."""

    def __init__(self, msg, rule):
        super().__init__(msg)
        self.rule = rule


class LabelMismatch(Reject):
    """The header's label is not the one the caller expects."""


class ParamsMismatch(Reject):
    """The header's network parameters are not the ones the caller expects
    (morps_decider::Error::Params, docs/network-parameters.md section 4.2)."""

    rule = "Params"


class StateMismatch(Reject):
    """The header's state is not one the caller admits."""


class OpeningReject(Reject):
    """A check of the opening's row half, on the tape, did not vanish."""


class Setup(Reject):
    """A call the artifact and files cannot answer: never the proof's
    fault (morps_decider's Setup and Shape)."""


STATE_KEY_ONLY, STATE_IS, STATE_ANY = "KeyOnly", "Is", "Any"


def state_admits(kind, value, public):
    """Whether the public item meets the state a caller accepts
    (morps_decider::State::admits): the key alone (32 bytes), this state's
    hex, or any state beside a key and its parameters (the item's last 32
    bytes)."""
    if kind == STATE_KEY_ONLY:
        return len(public) == 32
    if len(public) == 32 or not is_public_len(len(public)):
        return False
    if kind == STATE_IS:
        return public[-32:] == bytes.fromhex(value)
    if kind == STATE_ANY:
        return True
    raise ValueError(f"no state kind {kind!r}")


def params_of(public):
    """The parameters' bytes of a public item: those between the key and
    the state, none for a key alone (morps_decider's params_of)."""
    return public[32:-32] if len(public) > 32 else b""


def public_len_is_the_roles(art, n):
    """The public item's length a proof of `art` carries
    (docs/proof-format.md section 3.1): the key alone, or the key, the
    artifact's parameters (the inputs its tape reads past the key's and the
    state's) and the state; else proof.BadPublic (FileError::Public)."""
    from . import proof

    params = max(art.inputs - public_elems(0), 0)
    if not (is_public_len(n) and n in (KEY_BYTES, public_bytes(params))):
        raise proof.BadPublic(n)


def undecided(art):
    """(output, what it reads) for the first output of `art` the decider
    would hand on undecided, or None (morps_decider's `Error::Undecided`):
    each output, a claim's point or value the level hands on, must be built
    of constants, inputs, challenges and the outputs of calls naming a
    matrix, which the decider answers from the file."""
    seen = set()
    for j, root in enumerate(art.outputs):
        stack = [root]
        while stack:
            i = stack.pop()
            if i in seen:
                continue
            seen.add(i)
            n = art.nodes[i]
            reads = {"msg": "a sent element", "truth": "a true value", "z": "a committed cell"}.get(n[0])
            if n[0] == "leaf" and (n[1] >= len(art.calls) or art.calls[n[1]][4] is None):
                reads = "a call no file answers"
            if reads is not None:
                return j, reads
            stack.extend(_operands(n))
    return None


class Decided:
    """A decided level: the header, the relations and outputs, and the
    transcript after the whole proof."""

    def __init__(self, header, relations, outputs, transcript):
        self.header, self.relations, self.outputs, self.transcript = header, relations, outputs, transcript


class Decider:
    """A level's verifier in the plain meaning of section 9: artifacts
    admitted by hash, families by key (docs/family-key.md section 7),
    matrices from a cart.MatrixStore, proofs decided from their bytes.
    Pure: bytes in, verdict out."""

    def __init__(self, store):
        self.store, self.levels, self.families = store, {}, {}

    def admit(self, artifact_bytes):
        """Admit a level's artifact as a family of one role
        (morps_decider::Decider::admit); returns the artifact's hash."""
        from . import artifact as A
        from . import family

        h = A.hash_bytes(artifact_bytes)
        self.admit_family(family.encode([h]), [artifact_bytes])
        return h

    def admit_family(self, manifest, artifacts):
        """Admit a family (morps_decider::Decider::admit_family): its
        manifest (F1, F2) and exactly the artifacts it names (F4), each
        admitted; returns the family's key."""
        from . import artifact as A
        from . import family

        roles = family.decode(manifest)
        hashes = [A.hash_bytes(b) for b in artifacts]
        for h in hashes:
            if h not in roles:
                raise FamilyError(f"the artifact {h.hex()} is no role of the family", "NotInFamily")
        for r, h in enumerate(roles):
            if h not in hashes:
                raise FamilyError(f"role {r} of the family: its artifact was not handed in", "MissingRole")
        for b in artifacts:
            self._admit_artifact(b)
        self._one_params(roles)
        self._groups_hold(roles)
        key = family.key(manifest)
        self.families[key] = roles
        return key

    def _one_params(self, roles):
        """One count of network parameters a family (F9,
        morps_decider::Decider::one_params): every role's tape reads role 0's."""
        counts = [max(self.levels[h].inputs - public_elems(0), 0) for h in roles]
        for h, n in zip(roles, counts):
            if n != counts[0]:
                raise FamilyError(f"the role {h.hex()} reads {n} network parameters, the family's first {counts[0]}", "F9")

    def _groups_hold(self, roles):
        """Every group of every role held to the family
        (morps_decider::Decider::groups_hold): its role one of the family's
        (F5), its mode its role's artifact's magic's (F6), and the roles'
        systems in the level's declared table in group order (F8); a stand-in
        group to none of them."""
        from . import artifact as A

        for h in roles:
            parent, after = self.levels[h], 0
            for g, grp in enumerate(parent.level.groups):
                if grp.role == A.ROLE_NONE:
                    continue
                if grp.role >= len(roles):
                    raise FamilyError(f"group {g} of {h.hex()}: its role is no role of the family", "F5")
                child = self.levels[roles[grp.role]]
                if child.mode.word != grp.mode:
                    raise FamilyError(f"group {g} of {h.hex()}: its mode is not its role's artifact's", "F6")
                sys_ = A.system_hash(child)
                rest = parent.deferred[after:]
                if sys_ is None or sys_ not in rest:
                    raise FamilyError(f"group {g} of {h.hex()}: its role's system is not in its declared table in group order", "F8")
                after += rest.index(sys_) + 1

    def _admit_artifact(self, artifact_bytes):
        """Decode and validate a level's artifact, every output a value the
        run computes (undecided)."""
        from . import artifact as A

        art = A.decode(artifact_bytes)
        if not hasattr(art, "level"):
            raise A.ArtifactError("a level's artifact is expected, this tape has no level part", "L1")
        found = undecided(art)
        if found is not None:
            raise A.ArtifactError(f"output {found[0]} reads {found[1]}, which the decider does not decide", "Undecided")
        self.levels[art.hash] = art

    def _role(self, public, h):
        """The role of the artifact `h` in the family `public`'s key names (F7)."""
        roles = self.families.get(bytes(public[:32]))
        if roles is None:
            raise KeyMismatch(bytes(public[:32]).hex())
        if h not in roles:
            raise NotInFamily(h.hex())
        return roles.index(h)

    def role_of(self, data):
        """The role a proof file's header names: its artifact's in the family
        its key names (F7), for a caller that trusts the file's family."""
        return self._role(bytes(data[44:76]), bytes(data[8:40]))

    def decide(self, data, label, role, state_kind=STATE_ANY, state_value="", params=b""):
        """Decide a proof file (morps_decider::Decider::decide): the header
        selects an admitted artifact, the file parses against its shape, its
        public item has the role's length, its key is an admitted family's
        with the artifact the caller's `role` in it, the label, the
        parameters and the state are the caller's, and the level runs.
        Returns a Decided, or raises a proof.FileError or a Reject
        subclass."""
        from . import proof
        from .cart import CartError
        from .leaves import ShapeError

        if bytes(data[:8]) != proof.MAGIC:
            raise proof.BadMagic("not MORPSP01")
        if len(data) < 40:
            raise proof.Truncated("the header")
        art = self.levels.get(bytes(data[8:40]))
        if art is None:
            raise UnknownArtifact(bytes(data[8:40]).hex())
        pf = proof.decode(data, art)
        public_len_is_the_roles(art, len(pf.header.public))
        found = self._role(pf.header.public, art.hash)
        if found != role:
            raise RoleMismatch(f"a proof of role {found}, not {role}")
        if bytes(pf.header.label) != bytes(label):
            raise LabelMismatch(f"{bytes(pf.header.label)!r}")
        if params_of(bytes(pf.header.public)) != bytes(params):
            raise ParamsMismatch(params_of(bytes(pf.header.public)).hex())
        if not state_admits(state_kind, state_value, bytes(pf.header.public)):
            raise StateMismatch(bytes(pf.header.public).hex())
        try:
            return self._run(art, pf)
        except (ShapeError, CartError) as e:
            raise Setup(str(e)) from None

    def _run(self, art, pf):
        from .sponge import Transcript

        public = bytes(pf.header.public)
        public_len_is_the_roles(art, len(public))
        self._role(public, art.hash)
        msgs_u = [v for t, vals in pf.reads if t == TAG_UBAR for v in vals]
        leaves_ = self._answers(art, msgs_u)
        transcript = Transcript.keyed(bytes(pf.header.label), public)
        inputs = public_inputs(art, transcript)
        replay = ListReplay(pf.reads)
        env = _walk(art, leaves_, inputs, transcript, replay, Queries(pf.advice(), self._code))
        relations = env.relations()
        for j, c in enumerate(art.checks):
            if env.root(c) != 0:
                raise OpeningReject(f"check {j}")
        return Decided(pf.header, relations, [env.root(o) for o in art.outputs], transcript)

    def _code(self, h):
        """A query set's code: the matrix of content hash `h` from its file,
        asked for its rows at the positions only (cart.Matrix.code_at)."""
        return self.store.resolve(h)

    def _answers(self, art, u_bar):
        """Who answers each call: the file its matrix names, a pure leaf
        from its params, or the row half from ū
        (morps_artifact::calls::calls)."""
        from . import leaves as L

        out = []
        for i, (cid, param, args, n_out, matrix) in enumerate(art.calls):
            n_inputs = sum(1 if a[0] == "node" else a[3] - a[2] for a in args)
            if matrix is not None:
                m = self.store.resolve(art.matrices[matrix])
                out.append(L.matrix_leaf(cid, m, param, n_inputs, n_out))
            elif cid in ("level.coeff_mle", "level.sent_mle"):
                out.append(L.vector_mle(cid, param, n_inputs))
            elif cid == "pcs.row_mle":
                out.append(L.RowMle(param, u_bar))
            elif cid == "core.linear_map":
                out.append(L.DualsLinearMap())
            else:
                raise Setup(f"call {i} ({cid}) names no matrix and is no call of the opening's row half")
        return out
