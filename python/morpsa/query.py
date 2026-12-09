"""Query sets (docs/query-sets.md): an opening's authenticated reads of a
committed oracle, one record a set -- the mirror of morps_core::query.

`QuerySet` is the tape's form (artifact.py decodes and admits it), `check`
the one check every reader runs over a run's values (interp.py): the shape,
the nonces' and grinds' zero bits, the advice opened at the positions, each
leaf up its path against the cap entry its position names ("pcs merkle"),
each column's fold at the point against the code at its position ("pcs
query"). A refusal raises QueryReject under Rust's label and index.
"""

from collections import namedtuple

from . import cart
from .interp import Reject, Setup
from .sponge import MERKLE_LEAF, MERKLE_NODE, fresh_hash

# The bound on a set's log_domain (morps_core::query::MAX_LOG_DOMAIN).
MAX_LOG_DOMAIN = 40

QuerySet = namedtuple("QuerySet", "root queries log_domain grind rows salted point fold_grind matrix message")
QuerySet.__doc__ = """A set as the tape states it (morps_core::query::QuerySet):
`root`, `queries` and `message` ranges of atoms, `point` the fold's
challenges LSB-first, `matrix` its code's index in the matrix table."""


class QueryReject(Reject):
    """A set's check failed: `at` its label (VerifyError::Reject's), `index`
    Rust's index."""

    def __init__(self, at, index):
        super().__init__(f"{at} at {index}")
        self.at, self.index = at, index


def shape(queries, log_domain, root, rows, point, grinds):
    """morps_core::query::shape: a query at least, log_domain <= 40, a power
    of two of cap entries at most 2^log_domain, a row at least and a point of
    ceil(log2 rows) challenges, grinds <= 64. Returns L, or None."""
    cap = root // 2
    fits = (
        queries > 0
        and log_domain <= MAX_LOG_DOMAIN
        and root % 2 == 0
        and cap > 0
        and cap & (cap - 1) == 0
        and cap.bit_length() - 1 <= log_domain
        and rows > 0
        and point == max(0, (rows - 1).bit_length())
        and all(g <= 64 for g in grinds)
    )
    return log_domain - (cap.bit_length() - 1) if fits else None


def before(events):
    """The elements read before each squeeze (morps_core::query::before)."""
    out, read = [], 0
    for e in events:
        if e == ("squeeze",):
            out.append(read)
        else:
            read += e[2]
    return out


def nonces(s, before_):
    """The nonces' elements (QuerySet::nonces): the last element read before
    the first query squeeze, and, when the fold grinds, the last before each
    point challenge, in round order (the point reversed). None if one is
    not placed."""

    def last(c):
        return before_[c] - 1 if c < len(before_) and before_[c] > 0 else None

    folds = [last(c) for c in reversed(s.point)] if s.fold_grind else []
    pow_ = last(s.queries.start)
    return None if pow_ is None or None in folds else (pow_, folds)


def _digest(e):
    return e[0].to_bytes(16, "little") + e[1].to_bytes(16, "little")


def check(s, msgs, chs, before_, advice, code):
    """morps_core::query::check over a run's read elements `msgs` and
    challenges `chs`: `advice` has `open(positions, rows, salted, levels)`
    and `code` `code_at(u, positions)` (cart.Matrix)."""
    levels = shape(len(s.queries), s.log_domain, len(s.root), s.rows, len(s.point), (s.grind, s.fold_grind))
    placed = nonces(s, before_)
    if levels is None or placed is None:
        raise Setup("shape")
    pow_, folds = placed
    grinds = [chs[c + 1] for c in reversed(s.point)] if s.fold_grind else []

    def zero(x, bits, at, index):
        if (x >> 64) & ((1 << bits) - 1):
            raise QueryReject(at, index)

    zero(msgs[pow_], 64, "pcs nonce", 0)
    for i, n in enumerate(folds):
        zero(msgs[n], 64, "pcs fold nonce", i)
    queries = [chs[c] for c in s.queries]
    zero(queries[0], s.grind, "pcs grind", 0)
    for i, c in enumerate(grinds):
        zero(c, s.fold_grind, "pcs grind", 1 + i)
    q, rows = len(queries), s.rows
    at = [c & ((1 << s.log_domain) - 1) for c in queries]
    cells = advice.open(at, rows, s.salted, levels)
    n_salts = q if s.salted else 0
    if len(cells) != q * rows + n_salts + 2 * levels * q:
        raise Setup("shape: the advice answered other than the set's columns, salts and siblings")
    cols = [cells[j * rows : (j + 1) * rows] for j in range(q)]
    salts = cells[q * rows : q * rows + n_salts]
    sibs = cells[q * rows + n_salts :]
    tops = []
    for j, col in enumerate(cols):
        salt = salts[j].to_bytes(16, "little") if s.salted else b""
        tops.append(fresh_hash(MERKLE_LEAF, b"".join(x.to_bytes(16, "little") for x in col), salt))
    eq = cart.eq_table([chs[c] for c in s.point])
    folded = [cart.dot(eq[:rows], col) for col in cols]
    message = msgs[s.message.start : s.message.stop]
    if len(message) > code.num_cols or any(p >= code.num_rows for p in at):
        raise Setup("a message or a position past the code")
    coded = code.code_at(message, at)
    for j in range(q):
        for d in range(levels):
            sib = _digest(sibs[2 * (j * levels + d) : 2 * (j * levels + d) + 2])
            tops[j] = fresh_hash(MERKLE_NODE, tops[j] + sib if (at[j] >> d) & 1 == 0 else sib + tops[j])
    root = msgs[s.root.start : s.root.stop]
    if any(top != _digest(root[2 * (p >> levels) : 2 * (p >> levels) + 2]) for top, p in zip(tops, at, strict=True)):
        raise QueryReject("pcs merkle", 0)
    bad = next((j for j, (f, t) in enumerate(zip(folded, coded, strict=True)) if f != t), None)
    if bad is not None:
        raise QueryReject("pcs query", bad)
