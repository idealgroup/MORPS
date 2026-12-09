"""CART v5, the matrix artifact format: a reader, per docs/cart-format.md.

A file is parsed and validated once (`load`), every rule of the format a
typed refusal (`CartError` and its subclasses, one a rule family, as
morps_cart::Error names them); no IO happens here, a loader hands the bytes
in. A matrix (`Matrix`) answers the operations a decider reads over its
expression:

    apply(v)              M v
    apply_transpose(w)    M^T w
    mle_at(x, y)          M~(x, y), x[k] carrying row bit k
    entry(i, j)           one entry, the reference the others are tested on
    content_hash()        docs/cart-format.md section 8, stock hashlib SHA3

with the costs of docs/cart-format.md sections 5 and 7, but for `Relabel`'s MLE, whose
default is the factored operation 3: this reader holds no factored vectors
and materializes eq(x) over the node's row group, 2^r, refusing a group past
`MAX_RELABEL_MLE` bits (the catalog's one `Relabel`, `keccak.m`, has 12).

`Affine` (kind 13, minor 1) is read in both forms; its MLE is the sum over
the node's cells, O(N), not Rust's walk. The loader makes every refusal of
Rust's reader on the node but one: the walk's live-state bound
(`MAX_AFFINE_LIVE`), which needs the walk; such a file loads here and is
refused by Rust (python/README.md).

The builtins (Ntt, Phi, UntwistedDuals) are generated from the field, not read
from Rust; `Frob` is the bit form over an in-file child; replication is the
matrix's, a node sees its local blocks only.
"""

import hashlib
import struct
from collections import namedtuple

from . import f128

MAGIC = b"CART"
VERSION_MAJOR = 5
F128_MODULUS = 0x87
SECTION_ALIGN = 16
SECTION_HEADER_BYTES = 16
REQUIRED_ORDER = (b"HDR ", b"STRS", b"TWR ", b"U32S", b"CNST", b"BLKS", b"SPCE", b"REPL", b"NODE", b"MTRX")
MAX_SPACE_WIDTH = 63
MAX_NODE_DEPTH = 256
MAX_EXPANDED_NODES = 1 << 16
MAX_EXPANDED_WORDS = 1 << 22
MAX_NTT_DIM = 64
FROBENIUS_LOG_SLOTS = 7
BUILTIN_WIDTH = 128
MAX_RELABEL_MLE = 24
MAX_AFFINE_FIELDS = 16
MAX_AFFINE_STATE = 96
MAX_INJECTIVITY_CELLS = 1 << 22
U64_MAX = (1 << 64) - 1

CANON_VERSION = 2
HASH_DOMAIN = b"CART/matrix/v5\x00"

DOMAIN_STANDARD_COSET = 0
DOMAIN_SUBSPACE = 1

KIND_NTT, KIND_FROB, KIND_CSR, KIND_RUN_LIST, KIND_OUTER, KIND_ROT, KIND_ID, KIND_PHI, KIND_DUALS, KIND_KRON, KIND_SUM, KIND_RELABEL, KIND_AFFINE = range(1, 14)
FLAG_DENSE_ROWS = 1
FLAG_TABLE = 1
FLAG_PAIR = 1


# ------------------------------------------------------------ refusals


class CartError(Exception):
    """A file refused by a rule of docs/cart-format.md (morps_cart::Error)."""


class Truncated(CartError):
    """A section header runs past the end of the file."""


class SectionOverrun(CartError):
    """A section's length runs past the end of the file."""


class MissingSection(CartError):
    """A required section is absent."""


class DuplicateSection(CartError):
    """A required section appears twice."""


class SectionOutOfOrder(CartError):
    """A required section comes before one that must precede it."""


class BadSectionLength(CartError):
    """A section's payload is not a whole number of its records."""


class BadMagic(CartError):
    """The header's magic is not CART."""


class UnsupportedVersion(CartError):
    """A major version other than 5."""


class Reserved(CartError):
    """A reserved field, flag word or padding byte is not zero, or a node
    kind this reader does not know."""


class FieldMismatch(CartError):
    """The field identification record is not this field's."""


class BadUtf8(CartError):
    """A string is not UTF-8."""


class OutOfRange(CartError):
    """An id past its pool."""


class BadRange(CartError):
    """A pool range past the end of its pool, or a vector of another length."""


class SpaceTooWide(CartError):
    """A space of more than 63 bits."""


class BadRepl(CartError):
    """A replication pair that breaks section 5.3."""


class BadNode(CartError):
    """A node that breaks a rule of section 5, naming the node."""

    def __init__(self, node, what):
        super().__init__(f"node {node}: {what}")
        self.node, self.what = node, what


class MatrixCountMismatch(CartError):
    """The header's matrix count is not the MTRX section's."""


class NoMatrix(CartError):
    """No matrix of that name in the file."""


# ------------------------------------------------------------ eq helpers


def eq_table(point):
    """eq(point, .) over 2^len(point) indices, by doubling; bit k of the
    index is variable k (morps_field::eq_table)."""
    t = [1]
    for p in point:
        m = f128.multiplier(p) if len(t) >= 16 else (lambda v, p=p: f128.mul(p, v))
        hi = [m(v) for v in t]
        t = [v ^ h for v, h in zip(t, hi)] + hi
    return t


def eq_points(x, y):
    """eq(x, y) over one width: prod (1 + x_k + y_k)."""
    acc = 1
    for a, b in zip(x, y):
        acc = f128.mul(acc, 1 ^ a ^ b)
    return acc


def eq_at(x, index):
    """eq(x, index), index a constant integer."""
    acc = 1
    for k, a in enumerate(x):
        acc = f128.mul(acc, a if (index >> k) & 1 else 1 ^ a)
    return acc


class SplitEq:
    """eq(point, i) off two half-width tables."""

    def __init__(self, point):
        cut = len(point) // 2
        self.lo_bits = cut
        self.lo = eq_table(point[:cut])
        self.hi = eq_table(point[cut:])
        self.mask = len(self.lo) - 1

    def at(self, i):
        return f128.mul(self.lo[i & self.mask], self.hi[i >> self.lo_bits])


def eq_prefix(x, n):
    """sum_{i < n} eq(x, i), O(bits) products (section 5.2's Outer)."""
    if n == 1 << len(x):
        return 1
    acc, prod = 0, 1
    for k in range(len(x) - 1, -1, -1):
        if (n >> k) & 1:
            acc ^= f128.mul(prod, 1 ^ x[k])
            prod = f128.mul(prod, x[k])
        else:
            prod = f128.mul(prod, 1 ^ x[k])
    return acc


def eq_ranges(x, ranges):
    acc = 0
    for lo, hi in ranges:
        acc ^= eq_prefix(x, lo) ^ eq_prefix(x, hi)
    return acc


def dot(a, b):
    """<a, b>."""
    acc = 0
    for x, y in zip(a, b):
        if x and y:
            acc ^= f128.mul(x, y)
    return acc


def _set_contains(ranges, i):
    lo, hi = 0, len(ranges)
    while lo < hi:
        mid = (lo + hi) // 2
        if ranges[mid][0] <= i:
            lo = mid + 1
        else:
            hi = mid
    return lo > 0 and i < ranges[lo - 1][1]


def _fill(table, ranges, s):
    for lo, hi in ranges:
        table[lo:hi] = [s] * (hi - lo)


# ------------------------------------------------------------ the builtins


def packing_basis():
    """beta_u = x^u, u < 128 (section 6.1)."""
    return [1 << u for u in range(BUILTIN_WIDTH)]


def _trace(z):
    acc, cur = 0, z
    for _ in range(BUILTIN_WIDTH):
        acc ^= cur
        cur = f128.mul(cur, cur)
    return acc == 1


def dual_basis():
    """The trace dual of packing_basis: Tr_{F_{2^128}/F_2}(dual[u] beta[v]) =
    [u == v], by inverting the Gram matrix over F_2."""
    w, basis = BUILTIN_WIDTH, packing_basis()
    # beta_i beta_j = x^(i + j): the trace is read once a sum of exponents.
    traces = [_trace(f128.mul(basis[min(s, w - 1)], basis[s - min(s, w - 1)])) for s in range(2 * w - 1)]
    gram = [sum(traces[i + j] << j for j in range(w)) for i in range(w)]
    inv = [1 << i for i in range(w)]
    for col in range(w):
        pivot = next(r for r in range(col, w) if (gram[r] >> col) & 1)
        gram[col], gram[pivot] = gram[pivot], gram[col]
        inv[col], inv[pivot] = inv[pivot], inv[col]
        for r in range(w):
            if r != col and (gram[r] >> col) & 1:
                gram[r] ^= gram[col]
                inv[r] ^= inv[col]
    out = []
    for row in inv:
        acc = 0
        for j in range(w):
            if (row >> j) & 1:
                acc ^= basis[j]
        out.append(acc)
    return out


_PHI = []
_DUALS = []


def phi():
    """Phi as rows: phi()[k][u] = beta_u^(2^k)."""
    if not _PHI:
        w = BUILTIN_WIDTH
        rows = [[0] * w for _ in range(w)]
        for u, b0 in enumerate(packing_basis()):
            b = b0
            for k in range(w):
                rows[k][u] = b
                b = f128.mul(b, b)
        _PHI.extend(rows)
    return _PHI


def untwisted_duals():
    """D as rows: D[i][u] = (beta_u^v)^(2^(128 - i))."""
    if not _DUALS:
        w = BUILTIN_WIDTH
        rows = [[0] * w for _ in range(w)]
        for u, dual in enumerate(dual_basis()):
            chain, cur = [], dual
            for _ in range(128):
                chain.append(cur)
                cur = f128.mul(cur, cur)
            for i in range(w):
                rows[i][u] = chain[(128 - i) % 128]
        _DUALS.extend(rows)
    return _DUALS


def _inv(a):
    # a^(2^128 - 2): Fermat, by the squaring chain.
    acc, cur = 1, a
    for _ in range(1, 128):
        cur = f128.mul(cur, cur)
        acc = f128.mul(acc, cur)
    return acc


def check_ntt(log_msg, log_code, domain, node=0):
    """Section 6's bounds."""
    if domain not in (DOMAIN_STANDARD_COSET, DOMAIN_SUBSPACE):
        raise BadNode(node, "an NTT over an unknown evaluation domain")
    if log_code > MAX_NTT_DIM:
        raise BadNode(node, "an NTT whose log_code exceeds 64")
    if log_msg > log_code:
        raise BadNode(node, "an NTT whose log_msg exceeds log_code")


class AdditiveNtt:
    """The additive-FFT encoding matrix E[j, i] = X^_i(w_j) (section 6):
    2^log_code rows, 2^log_msg columns, on the coset u0 + span(beta_0..)
    or the plain subspace. `tables[t][b - t] = W^_t(beta_b)`,
    `offsets[t] = W^_t(u0)`, generated from the field."""

    def __init__(self, log_msg, log_code, domain, node=0):
        check_ntt(log_msg, log_code, domain, node)
        self.log_msg, self.log_code, self.domain = log_msg, log_code, domain
        n = log_code
        row = [1 << b for b in range(n)]  # beta_b = x^b
        point = 1 << 64 if domain == DOMAIN_STANDARD_COSET else 0
        self.tables, self.offsets = [], []
        for t in range(n):
            if t > 0:
                w_beta = row[0]
                row = [f128.mul(w, w ^ w_beta) for w in row[1:]]
                point = f128.mul(point, point ^ w_beta)
            inv = _inv(row[0])
            self.tables.append([f128.mul(w, inv) for w in row])
            self.offsets.append(f128.mul(point, inv))

    def w_hat(self, t, j):
        """W^_t(w_j) = W^_t(u0) + sum_{b >= t} bit_b(j) W^_t(beta_b)."""
        acc, rest, b = self.offsets[t], j >> t, 0
        table = self.tables[t]
        while rest:
            if rest & 1:
                acc ^= table[b]
            rest >>= 1
            b += 1
        return acc

    def entry(self, j, i):
        acc, rest, t = 1, i, 0
        while rest:
            if rest & 1:
                acc = f128.mul(acc, self.w_hat(t, j))
            rest >>= 1
            t += 1
        return acc

    def apply(self, msg):
        """E m: zero-pad and run the forward butterfly."""
        n = self.log_code
        buf = list(msg) + [0] * ((1 << n) - len(msg))
        for layer in range(n):
            t = n - layer - 1
            half = 1 << t
            for block in range(1 << layer):
                start = block << (t + 1)
                tw = self.w_hat(t, start)
                m = f128.multiplier(tw) if half >= 16 else None
                for idx0 in range(start, start + half):
                    idx1 = idx0 | half
                    v = buf[idx1]
                    u = buf[idx0]
                    if v:
                        u ^= m(v) if m else f128.mul(v, tw)
                    buf[idx0] = u
                    buf[idx1] = u ^ v
        return buf

    def apply_transpose(self, r):
        """r^T E: the network reversed, then truncated to the message."""
        n = self.log_code
        buf = list(r)
        for layer in range(n - 1, -1, -1):
            t = n - layer - 1
            half = 1 << t
            for block in range(1 << layer):
                start = block << (t + 1)
                tw = self.w_hat(t, start)
                m = f128.multiplier(tw) if half >= 16 else None
                for idx0 in range(start, start + half):
                    idx1 = idx0 | half
                    s = buf[idx0] ^ buf[idx1]
                    if s:
                        buf[idx1] ^= m(s) if m else f128.mul(s, tw)
                    buf[idx0] = s
        return buf[: 1 << self.log_msg]

    def _triangular(self, v, i, w):
        """The butterfly [[1,0],[w,1]] on bit i of v."""
        if w == 0:
            return
        bit = 1 << i
        m = f128.multiplier(w) if len(v) >= 16 else None
        for base in range(0, len(v), 2 * bit):
            for k in range(base, base + bit):
                if v[k]:
                    v[k | bit] ^= m(v[k]) if m else f128.mul(v[k], w)

    def left_mult(self, point):
        """E^T eq(point) over the message indices, O(2^k k n)."""
        n_r = self.log_msg
        g = [0] * (1 << n_r)
        g[0] = 1
        for i in range(n_r):
            self._triangular(g, i, self.offsets[i])
        for b, p in enumerate(point):
            h = list(g)
            for i in range(min(n_r, b + 1)):
                self._triangular(h, i, self.tables[i][b - i])
            m = f128.multiplier(p)
            g = [x ^ (m(x ^ y) if x != y else 0) for x, y in zip(g, h)]
        return g

    def mle_eval(self, row, col):
        return dot(self.left_mult(row), eq_table(col))

    def row_dot(self, j, u):
        """(E u)[j], u zero-extended, by the row alone: row j is the tensor
        of (1, W^_t(w_j)) over the message bits, so u folds a bit at a time,
        low bit first, u'[m] = u[2m] + W^_t(w_j) u[2m+1]. No codeword."""
        buf, t = list(u), 0
        while len(buf) > 1:
            c = self.w_hat(t, j)
            if len(buf) % 2:
                buf.append(0)
            mul = f128.multiplier(c) if len(buf) >= 16 else (lambda x: f128.mul(c, x))
            buf = [buf[2 * m] ^ mul(buf[2 * m + 1]) for m in range(len(buf) // 2)]
            t += 1
        return buf[0] if buf else 0


# ------------------------------------------------------------ the nodes


class Node:
    """One node over its groups: `rows`, `cols` the blocks' widths, r and c
    their sums. A shared node is one object: every reference gives it the
    same groups (section 5.6)."""

    def __init__(self, rows, cols):
        self.rows, self.cols = rows, cols
        self.r, self.c = sum(rows), sum(cols)

    def walk(self, base=(0, 0)):
        """Every stored entry as (row, col, value). Refused for generated
        and derived bodies."""
        raise CartError(f"{type(self).__name__}: no stored entries to walk")

    def row_dot(self, j, v):
        """Row j dotted with v (v at most the columns, zero-extended), by
        entries: what code.at asks a body that has no faster row."""
        acc = 0
        for i, x in enumerate(v):
            if x:
                acc ^= f128.mul(self.entry(j, i), x)
        return acc


class Id(Node):
    def apply(self, v):
        return list(v)

    apply_transpose = apply

    def mle(self, x, y):
        return eq_points(x, y)

    def entry(self, i, j):
        return 1 if i == j else 0

    def walk(self, base=(0, 0)):
        for i in range(1 << self.r):
            yield base[0] + i, base[1] + i, 1

    def canon(self, out, h):
        out.append(b"\x07")


def _put_set(out, ranges):
    out.append(struct.pack("<I", len(ranges)))
    for lo, hi in ranges:
        out.append(struct.pack("<II", lo, hi))


class Outer(Node):
    """The rank-one 0/1 matrix 1_S 1_T^T."""

    def __init__(self, rows, cols, row_set, col_set):
        super().__init__(rows, cols)
        self.row_set, self.col_set = row_set, col_set

    def _indicator(self, ranges, bits, s):
        t = [0] * (1 << bits)
        _fill(t, ranges, s)
        return t

    def _sum(self, ranges, v):
        acc = 0
        for lo, hi in ranges:
            for x in v[lo:hi]:
                acc ^= x
        return acc

    def apply(self, v):
        return self._indicator(self.row_set, self.r, self._sum(self.col_set, v))

    def apply_transpose(self, w):
        return self._indicator(self.col_set, self.c, self._sum(self.row_set, w))

    def mle(self, x, y):
        return f128.mul(eq_ranges(x, self.row_set), eq_ranges(y, self.col_set))

    def entry(self, i, j):
        return 1 if _set_contains(self.row_set, i) and _set_contains(self.col_set, j) else 0

    def walk(self, base=(0, 0)):
        for lo, hi in self.row_set:
            for i in range(lo, hi):
                for clo, chi in self.col_set:
                    for j in range(clo, chi):
                        yield base[0] + i, base[1] + j, 1

    def canon(self, out, h):
        out.append(b"\x05")
        _put_set(out, self.row_set)
        _put_set(out, self.col_set)


class RunList(Node):
    """Runs (row0, n, col0): a one at (row0 + i, col0 + i)."""

    def __init__(self, rows, cols, runs):
        super().__init__(rows, cols)
        self.runs = runs

    def apply(self, v):
        out = [0] * (1 << self.r)
        for row0, n, col0 in self.runs:
            out[row0 : row0 + n] = v[col0 : col0 + n]
        return out

    def apply_transpose(self, w):
        out = [0] * (1 << self.c)
        for row0, n, col0 in self.runs:
            for i in range(n):
                out[col0 + i] ^= w[row0 + i]
        return out

    def _aligned(self):
        return all(n & (n - 1) == 0 and row0 % n == 0 and col0 % n == 0 for row0, n, col0 in self.runs)

    def mle(self, x, y):
        if self._aligned():
            acc = 0
            for row0, n, col0 in self.runs:
                m = n.bit_length() - 1
                acc ^= f128.mul(f128.mul(eq_at(x[m:], row0 >> m), eq_at(y[m:], col0 >> m)), eq_points(x[:m], y[:m]))
            return acc
        rows, cols = SplitEq(x), SplitEq(y)
        acc = 0
        for row0, n, col0 in self.runs:
            for i in range(n):
                acc ^= f128.mul(rows.at(row0 + i), cols.at(col0 + i))
        return acc

    def entry(self, i, j):
        src = self.source(i)
        return 1 if src is not None and src == j else 0

    def source(self, i):
        """The column row i reads, or None for a zero row."""
        runs = self.runs
        lo, hi = 0, len(runs)
        while lo < hi:
            mid = (lo + hi) // 2
            if runs[mid][0] <= i:
                lo = mid + 1
            else:
                hi = mid
        if lo == 0:
            return None
        row0, n, col0 = runs[lo - 1]
        return col0 + i - row0 if i < row0 + n else None

    def walk(self, base=(0, 0)):
        for row0, n, col0 in self.runs:
            for i in range(n):
                yield base[0] + row0 + i, base[1] + col0 + i, 1

    def canon(self, out, h):
        out.append(b"\x04" + struct.pack("<I", len(self.runs)))
        for run in self.runs:
            out.append(struct.pack("<III", *run))


def _rot_mle(x, y, s):
    """The carry automaton: sum_{z'} eq(y, z') eq(x, z' + s). O(w)."""
    c0, c1 = 1, 0
    for k in range(len(x)):
        sb = (s >> k) & 1
        n0, n1 = 0, 0
        for zb in (0, 1):
            wy = y[k] if zb else 1 ^ y[k]
            for carry, weight in ((0, c0), (1, c1)):
                bit = zb ^ sb ^ carry
                term = f128.mul(f128.mul(weight, wy), x[k] if bit else 1 ^ x[k])
                if (zb and sb) or (zb and carry) or (sb and carry):
                    n1 ^= term
                else:
                    n0 ^= term
        c0, c1 = n0, n1
    return c0 ^ c1


class Rot(Node):
    """out[(t, z)] = in[(t, z - s_t mod 2^w_b)]."""

    def __init__(self, rows, cols, block, amount, table):
        super().__init__(rows, cols)
        self.block, self.amount, self.table = block, amount, table
        self.offset = sum(rows[:block])
        self.width = rows[block]
        self.total = self.r

    def _other(self, i):
        return (i & ((1 << self.offset) - 1)) | ((i >> (self.offset + self.width)) << self.offset)

    def _z(self, i):
        return (i >> self.offset) & ((1 << self.width) - 1)

    def _with_z(self, i, z):
        return (i & ~(((1 << self.width) - 1) << self.offset)) | (z << self.offset)

    def _amount(self, i):
        return self.table[self._other(i)] if self.table is not None else self.amount

    def _src(self, i):
        mask = (1 << self.width) - 1
        return self._with_z(i, (self._z(i) + mask + 1 - self._amount(i)) & mask)

    def apply(self, v):
        return [v[self._src(i)] for i in range(1 << self.r)]

    def apply_transpose(self, w):
        out = [0] * (1 << self.r)
        for i, x in enumerate(w):
            out[self._src(i)] ^= x
        return out

    def mle(self, x, y):
        o, w = self.offset, self.width
        xb, yb = x[o : o + w], y[o : o + w]
        xt = x[:o] + x[o + w :]
        yt = y[:o] + y[o + w :]
        if self.table is None:
            return f128.mul(_rot_mle(xb, yb, self.amount), eq_points(xt, yt))
        ex, ey = eq_table(xt), eq_table(yt)
        acc = 0
        for s, a, b in zip(self.table, ex, ey):
            acc ^= f128.mul(f128.mul(a, b), _rot_mle(xb, yb, s))
        return acc

    def entry(self, i, j):
        return 1 if self._src(i) == j else 0

    def source(self, i):
        return self._src(i)

    def walk(self, base=(0, 0)):
        for i in range(1 << self.r):
            yield base[0] + i, base[1] + self._src(i), 1

    def canon(self, out, h):
        out.append(b"\x06" + struct.pack("<I", self.block))
        if self.table is None:
            out.append(b"\x00" + struct.pack("<I", self.amount))
        else:
            out.append(b"\x01")
            out.append(struct.pack(f"<{len(self.table)}I", *self.table))


class Csr(Node):
    """Sparse rows; every entry one unless in the exception list."""

    def __init__(self, rows, cols, row_spans, entries, exceptions):
        super().__init__(rows, cols)
        # row_spans: [(row, start, end)]; exceptions: {entry index: value}.
        self.row_spans, self.entries, self.exceptions = row_spans, entries, exceptions
        self.col_of = None

    def iter_rows(self):
        for row, s, e in self.row_spans:
            yield row, s, e

    def walk(self, base=(0, 0)):
        exc = self.exceptions
        for row, s, e in self.row_spans:
            for k in range(s, e):
                yield base[0] + row, base[1] + self.entries[k], exc.get(k, 1)

    def apply(self, v):
        out = [0] * (1 << self.r)
        for r, c, val in self.walk():
            if v[c]:
                out[r] ^= v[c] if val == 1 else f128.mul(val, v[c])
        return out

    def apply_transpose(self, w):
        out = [0] * (1 << self.c)
        for r, c, val in self.walk():
            if w[r]:
                out[c] ^= w[r] if val == 1 else f128.mul(val, w[r])
        return out

    def weighted(self, x, weight):
        """sum d eq(x, r) weight(c) over the entries, one eq(x, r) a row."""
        rows = SplitEq(x)
        exc, entries = self.exceptions, self.entries
        acc = 0
        for row, s, e in self.row_spans:
            row_acc = 0
            for k in range(s, e):
                wc = weight(entries[k])
                d = exc.get(k, 1)
                row_acc ^= wc if d == 1 else f128.mul(d, wc)
            acc ^= f128.mul(rows.at(row), row_acc)
        return acc

    def mle(self, x, y):
        cols = SplitEq(y)
        return self.weighted(x, cols.at)

    def entry(self, i, j):
        span = None
        lo, hi = 0, len(self.row_spans)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.row_spans[mid][0] < i:
                lo = mid + 1
            else:
                hi = mid
        if lo < len(self.row_spans) and self.row_spans[lo][0] == i:
            span = self.row_spans[lo]
        if span is None:
            return 0
        _, s, e = span
        for k in range(s, e):
            if self.entries[k] == j:
                return self.exceptions.get(k, 1)
        return 0

    def canon(self, out, h):
        out.append(b"\x03" + struct.pack("<I", len(self.row_spans)))
        exc, entries = self.exceptions, self.entries
        for row, s, e in self.row_spans:
            out.append(struct.pack("<II", row, e - s))
            for k in range(s, e):
                out.append(struct.pack("<I", entries[k]) + exc.get(k, 1).to_bytes(16, "little"))


class Ntt(Node):
    def __init__(self, rows, cols, log_msg, log_code, domain, node):
        super().__init__(rows, cols)
        self.e = AdditiveNtt(log_msg, log_code, domain, node)

    def apply(self, v):
        return self.e.apply(v)

    def apply_transpose(self, w):
        return self.e.apply_transpose(w)

    def mle(self, x, y):
        return self.e.mle_eval(x, y)

    def entry(self, i, j):
        return self.e.entry(i, j)

    def row_dot(self, j, v):
        return self.e.row_dot(j, v)

    def canon(self, out, h):
        e = self.e
        out.append(b"\x01" + struct.pack("<III", e.log_msg, e.log_code, e.domain))


class _Dense(Node):
    """A builtin: dense on its table, w^2 operations."""

    tag = b""

    def __init__(self, rows, cols, width, table):
        super().__init__(rows, cols)
        self.width, self.table = width, table

    def apply(self, v):
        return [dot(row, v) for row in self.table]

    def apply_transpose(self, w):
        out = [0] * self.width
        for row, x in zip(self.table, w):
            for u, m in enumerate(row):
                out[u] ^= f128.mul(m, x)
        return out

    def mle(self, x, y):
        ex, ey = eq_table(x), eq_table(y)
        acc = 0
        for row, a in zip(self.table, ex):
            acc ^= f128.mul(a, dot(row, ey))
        return acc

    def entry(self, i, j):
        return self.table[i][j]

    def canon(self, out, h):
        out.append(self.tag + struct.pack("<I", self.width))


class Phi(_Dense):
    tag = b"\x08"


class UntwistedDuals(_Dense):
    tag = b"\x09"


def _kron_lines(v, hi_in, hi_out, lo_in, lo_out, op_lo, op_hi):
    """op_hi (x) op_lo on v: op_lo along the low index of each high slice,
    then op_hi along the high index of each low line."""
    mid = [0] * (1 << (hi_in + lo_out))
    n_lo = 1 << lo_in
    for h in range(1 << hi_in):
        mid[h << lo_out : (h + 1) << lo_out] = op_lo(v[h * n_lo : (h + 1) * n_lo])
    out = [0] * (1 << (hi_out + lo_out))
    for low in range(1 << lo_out):
        line = [mid[(h << lo_out) | low] for h in range(1 << hi_in)]
        for h, x in enumerate(op_hi(line)):
            out[(h << lo_out) | low] = x
    return out


class Kron(Node):
    """A (hi) (x) B (lo), B on the low split blocks."""

    def __init__(self, rows, cols, hi, lo, split_rows, split_cols):
        super().__init__(rows, cols)
        self.hi, self.lo = hi, lo
        self.split_rows, self.split_cols = split_rows, split_cols

    def apply(self, v):
        return _kron_lines(v, self.hi.c, self.hi.r, self.lo.c, self.lo.r, self.lo.apply, self.hi.apply)

    def apply_transpose(self, w):
        return _kron_lines(w, self.hi.r, self.hi.c, self.lo.r, self.lo.c, self.lo.apply_transpose, self.hi.apply_transpose)

    def mle(self, x, y):
        lr, lc = self.lo.r, self.lo.c
        return f128.mul(self.lo.mle(x[:lr], y[:lc]), self.hi.mle(x[lr:], y[lc:]))

    def entry(self, i, j):
        lr, lc = self.lo.r, self.lo.c
        return f128.mul(self.lo.entry(i & ((1 << lr) - 1), j & ((1 << lc) - 1)), self.hi.entry(i >> lr, j >> lc))

    def walk(self, base=(0, 0)):
        rs, cs = self.lo.r, self.lo.c
        for r, c, v in self.hi.walk():
            for a, b, w in self.lo.walk((base[0] + (r << rs), base[1] + (c << cs))):
                yield a, b, v if w == 1 else f128.mul(v, w)

    def canon(self, out, h):
        out.append(b"\x0a" + struct.pack("<II", self.split_rows, self.split_cols))
        self.hi.canon(out, h)
        self.lo.canon(out, h)


class Sum(Node):
    def __init__(self, rows, cols, a, b):
        super().__init__(rows, cols)
        self.a, self.b = a, b

    def apply(self, v):
        return [x ^ y for x, y in zip(self.a.apply(v), self.b.apply(v))]

    def apply_transpose(self, w):
        return [x ^ y for x, y in zip(self.a.apply_transpose(w), self.b.apply_transpose(w))]

    def mle(self, x, y):
        return self.a.mle(x, y) ^ self.b.mle(x, y)

    def entry(self, i, j):
        return self.a.entry(i, j) ^ self.b.entry(i, j)

    def walk(self, base=(0, 0)):
        yield from self.a.walk(base)
        yield from self.b.walk(base)

    def canon(self, out, h):
        x, y = [], []
        self.a.canon(x, h)
        self.b.canon(y, h)
        x, y = b"".join(x), b"".join(y)
        out.append(b"\x0b")
        out.append(min(x, y))
        out.append(max(x, y))


AffineMap = namedtuple("AffineMap", "bits offset fields")  # fields: (lg, lo, extent, stride)


def _cells(m):
    """(local, flat) per in-range box cell, field 0 fastest (Rust's
    AffineMap::cells)."""
    out = [(0, m.offset)]
    shift = 0
    for lg, lo, extent, stride in m.fields:
        out = [(loc | (x << shift), fl + stride * x) for x in range(lo, extent) for loc, fl in out]
        shift += lg
    # The comprehension runs the new field outermost: field 0 stays fastest.
    return out


class Affine(Node):
    """A 0/1 partial injection over a box (section 5.2): Map
    M[idx(x)][x] = 1, or Pair M[a(x)][b(x)] = 1. The MLE is the sum over
    the cells, O(N), not Rust's walk."""

    def __init__(self, rows, cols, a, b):
        super().__init__(rows, cols)
        self.a, self.b = a, b  # b is None for a Map
        self._cells, self._set = None, None

    @property
    def cells(self):
        """(row, col) per box cell, built on first use: loading costs no
        enumeration."""
        if self._cells is None:
            if self.b is None:
                self._cells = [(fl, loc) for loc, fl in _cells(self.a)]
            else:
                self._cells = [(x, y) for (_, x), (_, y) in zip(_cells(self.a), _cells(self.b))]
        return self._cells

    def apply(self, v):
        out = [0] * (1 << self.r)
        for i, j in self.cells:
            out[i] ^= v[j]
        return out

    def apply_transpose(self, w):
        out = [0] * (1 << self.c)
        for i, j in self.cells:
            out[j] ^= w[i]
        return out

    def mle(self, x, y):
        rows, cols = SplitEq(x), SplitEq(y)
        acc = 0
        for i, j in self.cells:
            acc ^= f128.mul(rows.at(i), cols.at(j))
        return acc

    def entry(self, i, j):
        if self._set is None:
            self._set = set(self.cells)
        return 1 if (i, j) in self._set else 0

    def walk(self, base=(0, 0)):
        for i, j in self.cells:
            yield base[0] + i, base[1] + j, 1

    def canon(self, out, h):
        a, b = self.a, self.b
        if b is None:
            out.append(b"\x0d\x00" + struct.pack("<II", a.offset, len(a.fields)))
            for f in a.fields:
                out.append(struct.pack("<4I", *f))
        else:
            out.append(b"\x0d\x01" + struct.pack("<III", a.offset, b.offset, len(a.fields)))
            for f, g in zip(a.fields, b.fields):
                out.append(struct.pack("<5I", *f, g[3]))


def _affine_map_ok(m):
    """morps_cart::affine::AffineMap::new's rules on a 64-bit usize: strides
    at least one, ranges non-empty, extent <= 2^lg, the widths and the top
    corner inside a usize and the corner inside `bits`, injective on the box
    (the nesting test, else at most MAX_INJECTIVITY_CELLS cells
    enumerated)."""
    if m.bits >= 64:
        return False
    local = 0
    for lg, lo, extent, stride in m.fields:
        if stride == 0 or lg >= 64 or lo >= extent or extent > 1 << lg:
            return False
        local += lg
        if local >= 64:
            return False
    top = m.offset
    for lg, lo, extent, stride in m.fields:
        span = stride * (extent - 1)
        top += span
        if span > U64_MAX or top > U64_MAX:
            return False
    if top >> m.bits:
        return False
    span, nested = 0, True
    for lg, lo, extent, stride in sorted(m.fields, key=lambda f: f[3]):
        nested = nested and stride > span
        span += stride * (extent - lo - 1)
    if nested:
        return True
    total = 1
    for lg, lo, extent, stride in m.fields:
        total *= extent - lo
    if total > MAX_INJECTIVITY_CELLS:
        return False
    flats = [fl for _, fl in _cells(m)]
    return len(set(flats)) == len(flats)


def _tz(v):
    return (v & -v).bit_length() - 1


def _affine_packed(maps, is_map):
    """docs/affine-walk.md section 2.2 and 2.4: the positions of the walk's
    registers that some read bit lands in, both sides (a Map's second side
    its box's local index)."""
    if is_map:
        base, local = 0, []
        for lg, lo, extent, stride in maps[0].fields:
            local.append((lg, lo, extent, 1 << base))
            base += lg
        maps = [maps[0], AffineMap(base, 0, local)]
    e = []
    for lg, lo, extent, stride in maps[0].fields:
        b = (extent - 1).bit_length()
        e.append(max(b, min(lg, max(maps[0].bits - _tz(stride), 0))) if is_map else b)
    total = 0
    for m in maps:
        ts = [_tz(f[3]) for f in m.fields]
        landed = [False] * m.bits
        for t, ef in zip(ts, e):
            for j in range(ef):
                landed[t + j] = True
        starts = []
        for q in range(m.bits):
            low = (m.offset & ((1 << q) - 1)) + sum(
                stride * min(extent - 1, (1 << (q - t)) - 1)
                for (lg, lo, extent, stride), t in zip(m.fields, ts) if q > t)
            if q == 0 or low < 1 << q:
                starts.append(q)
        for start, end in zip(starts, starts[1:] + [m.bits]):
            if any(landed[start:end]):
                total += end - start
    return total


def _on_bits(v, offset, width, op):
    out = [0] * len(v)
    size, stride = 1 << width, 1 << offset
    tails = len(v) >> (offset + width)
    for t in range(tails):
        base = t << (offset + width)
        for low in range(stride):
            local = [v[base + low + (k << offset)] for k in range(size)]
            for k, x in enumerate(op(local)):
                out[base + low + (k << offset)] = x
    return out


class Relabel(Node):
    """P B: B with rows relabelled by the permutation-like P on a group of
    its row blocks."""

    def __init__(self, rows, cols, perm, body, group_start, group_len):
        super().__init__(rows, cols)
        self.perm, self.body = perm, body
        self.group_start, self.group_len = group_start, group_len
        self.offset = sum(rows[:group_start])
        self.width = sum(rows[group_start : group_start + group_len])

    def apply(self, v):
        return _on_bits(self.body.apply(v), self.offset, self.width, self.perm.apply)

    def apply_transpose(self, w):
        return self.body.apply_transpose(_on_bits(w, self.offset, self.width, self.perm.apply_transpose))

    def mle(self, x, y):
        if self.r > MAX_RELABEL_MLE:
            raise CartError(f"a Relabel of {self.r} row bits: this reader materializes eq(x) over the row group")
        return dot(self.apply_transpose(eq_table(x)), eq_table(y))

    def entry(self, i, j):
        mask = (1 << self.width) - 1
        sub = (i >> self.offset) & mask
        src = self.perm.source(sub)
        if src is None:
            return 0
        base = i & ~(mask << self.offset)
        return self.body.entry(base | (src << self.offset), j)

    def walk(self, base=(0, 0)):
        by_row = {}
        for r, c, v in self.body.walk():
            by_row.setdefault(r, []).append((c, v))
        mask = (1 << self.width) - 1
        for i in range(1 << self.r):
            held = i & ~(mask << self.offset)
            k = self.perm.source((i >> self.offset) & mask)
            if k is not None:
                for c, v in by_row.get(held | (k << self.offset), ()):
                    yield base[0] + i, base[1] + c, v

    def canon(self, out, h):
        out.append(b"\x0c" + struct.pack("<II", self.group_start, self.group_len))
        self.perm.canon(out, h)
        self.body.canon(out, h)


def _spread_powers(y):
    """(I (x) Phi^T) y."""
    t = phi()
    out = [0] * len(y)
    for cell in range(len(y) >> 7):
        ys = y[cell * 128 : (cell + 1) * 128]
        if not any(ys):
            continue
        for k, v in enumerate(ys):
            if v:
                m = f128.multiplier(v)
                for u in range(128):
                    out[cell * 128 + u] ^= m(t[k][u])
    return out


class Frob(Node):
    """B (I (x) Phi_128): the bit form over a field form in the same file;
    the child's column block 0 is the power axis, the slot axis here."""

    def __init__(self, rows, cols, child):
        super().__init__(rows, cols)
        self.child = child
        self.read_cells = None

    def apply(self, v):
        t = phi()
        out = [0] * len(v)
        if isinstance(self.child, Csr):
            if self.read_cells is None:
                self.read_cells = sorted({c >> 7 for c in self.child.entries})
            cells = self.read_cells
        else:
            cells = range(len(v) >> 7)
        for cell in cells:
            slots = v[cell * 128 : (cell + 1) * 128]
            for k in range(128):
                out[cell * 128 + k] = dot(t[k], slots)
        return self.child.apply(out)

    def apply_transpose(self, w):
        return _spread_powers(self.child.apply_transpose(w))

    def mle(self, x, y):
        s, c = y[:7], y[7:]
        t = phi()
        es = eq_table(s)
        powers = [dot(row, es) for row in t]
        if isinstance(self.child, Csr):
            cells = SplitEq(c)
            return self.child.weighted(x, lambda col: f128.mul(cells.at(col >> 7), powers[col & 127]))
        left = self.child.apply_transpose(eq_table(x))
        ec = eq_table(c)
        acc = 0
        for cell, e in enumerate(ec):
            acc ^= f128.mul(e, dot(left[cell * 128 : (cell + 1) * 128], powers))
        return acc

    def entry(self, i, j):
        cell, slot = j >> 7, j & 127
        t = phi()
        acc = 0
        for k in range(128):
            m = self.child.entry(i, (cell << 7) | k)
            if m:
                acc ^= f128.mul(m, t[k][slot])
        return acc

    def canon(self, out, h):
        inner = []
        inner_h = _HashSink(h)
        self.child.canon(inner, h)
        inner_h.update(b"".join(inner))
        out.append(b"\x02" + inner_h.digest())


class _HashSink:
    def __init__(self, header):
        self.h = hashlib.sha3_256(HASH_DOMAIN + header)

    def update(self, b):
        self.h.update(b)

    def digest(self):
        return self.h.digest()


# ------------------------------------------------------------ the matrix

Block = namedtuple("Block", "name log_size")
Space = namedtuple("Space", "name block_start block_len")


def _axis(blocks, replicated):
    """(repl, local) as (bit offset, width) lists, repl in replication
    order, local in block order."""
    offsets, off = [], 0
    for b in blocks:
        offsets.append(off)
        off += b.log_size
    repl = [(offsets[k], blocks[k].log_size) for k in replicated]
    local = [(offsets[k], blocks[k].log_size) for k in range(len(blocks)) if k not in replicated]
    return repl, local


def _compose(axis, instance, local):
    repl, loc = axis
    out, p = 0, 0
    for off, w in repl:
        out |= ((instance >> p) & ((1 << w) - 1)) << off
        p += w
    q = 0
    for off, w in loc:
        out |= ((local >> q) & ((1 << w) - 1)) << off
        q += w
    return out


def _split(axis, full):
    repl, loc = axis
    inst, local, p, q = 0, 0, 0, 0
    for off, w in repl:
        inst |= ((full >> off) & ((1 << w) - 1)) << p
        p += w
    for off, w in loc:
        local |= ((full >> off) & ((1 << w) - 1)) << q
        q += w
    return inst, local


def _coords(p, blocks):
    return [c for off, w in blocks for c in p[off : off + w]]


class Matrix:
    """A matrix resolved against its file: spaces, replication, and its
    body."""

    def __init__(self, cart, rec_id, name, row_blocks, col_blocks, repls, root):
        self.cart, self.id, self.name = cart, rec_id, name
        self.row_blocks, self.col_blocks, self.repls = row_blocks, col_blocks, repls
        self.root = root
        self.rows_axis = _axis(row_blocks, [r for r, _ in repls])
        self.cols_axis = _axis(col_blocks, [c for _, c in repls])
        self.row_width = sum(b.log_size for b in row_blocks)
        self.col_width = sum(b.log_size for b in col_blocks)
        self.repl_width = sum(w for _, w in self.rows_axis[0])
        self._hash = None
        self._column = None

    @property
    def num_rows(self):
        return 1 << self.row_width

    @property
    def num_cols(self):
        return 1 << self.col_width

    def cubes(self):
        return self.row_width, self.col_width

    def header(self):
        parts = [bytes([CANON_VERSION])]
        for blocks in (self.row_blocks, self.col_blocks):
            parts.append(struct.pack("<I", len(blocks)))
            for b in blocks:
                parts.append(struct.pack("<I", b.log_size))
        repls = sorted(self.repls)
        parts.append(struct.pack("<I", len(repls)))
        for r, c in repls:
            parts.append(struct.pack("<II", r, c))
        return b"".join(parts)

    def canonical_bytes(self):
        h = self.header()
        out = [h]
        self.root.canon(out, h)
        return b"".join(out)

    def content_hash(self):
        """SHA3-256 over the domain, then the canonical bytes (section 8)."""
        if self._hash is None:
            self._hash = hashlib.sha3_256(HASH_DOMAIN + self.canonical_bytes()).digest()
        return self._hash

    def _check(self, got, want, what):
        if got != want:
            raise BadRange(f"{what}: {got}, the matrix has {want}")

    def apply(self, v):
        self._check(len(v), self.num_cols, "input vector length")
        if self.repl_width == 0:
            return self.root.apply(list(v))
        out = [0] * self.num_rows
        lc = 1 << (self.col_width - self.repl_width)
        lr = 1 << (self.row_width - self.repl_width)
        for inst in range(1 << self.repl_width):
            local = [v[_compose(self.cols_axis, inst, i)] for i in range(lc)]
            for j, x in enumerate(self.root.apply(local)):
                out[_compose(self.rows_axis, inst, j)] ^= x
        return out

    def apply_transpose(self, w):
        self._check(len(w), self.num_rows, "row vector length")
        if self.repl_width == 0:
            return self.root.apply_transpose(list(w))
        out = [0] * self.num_cols
        lr = 1 << (self.row_width - self.repl_width)
        for inst in range(1 << self.repl_width):
            local = [w[_compose(self.rows_axis, inst, j)] for j in range(lr)]
            for i, x in enumerate(self.root.apply_transpose(local)):
                out[_compose(self.cols_axis, inst, i)] ^= x
        return out

    def code_at(self, v, positions):
        """(M v)[p] at each position, v zero-extended to the columns, each a
        row of M dotted with v (the body's row_dot): the product is never
        formed (code.at, docs/verifier-artifact-format.md section 7). The
        caller has checked len(v) <= num_cols and every p < num_rows."""
        v = list(v) + [0] * (self.num_cols - len(v))
        lc = 1 << (self.col_width - self.repl_width)
        out = []
        for p in positions:
            inst, j = _split(self.rows_axis, p)
            local = v if self.repl_width == 0 else [v[_compose(self.cols_axis, inst, i)] for i in range(lc)]
            out.append(self.root.row_dot(j, local))
        return out

    def mle_at(self, x, y):
        """M~(x, y): x[k] row bit k, y[k] column bit k; replication factors
        out as prod eq(x_a, y_a)."""
        self._check(len(x), self.row_width, "row point length")
        self._check(len(y), self.col_width, "column point length")
        xi, xl = _coords(x, self.rows_axis[0]), _coords(x, self.rows_axis[1])
        yi, yl = _coords(y, self.cols_axis[0]), _coords(y, self.cols_axis[1])
        return f128.mul(eq_points(xi, yi), self.root.mle(xl, yl))

    def entry(self, row, col):
        r_inst, y = _split(self.rows_axis, row)
        c_inst, x = _split(self.cols_axis, col)
        return 0 if r_inst != c_inst else self.root.entry(y, x)

    def walk_local(self):
        """One instance's stored entries, in local indices."""
        return self.root.walk()

    def sparse_column(self):
        """A one-column, unreplicated matrix as {row: value}, summed
        (morps_decider::SparseColumn): what a contraction reads."""
        if self._column is None:
            if self.num_cols != 1 or self.repl_width != 0:
                raise CartError("a sparse column is of an unreplicated one-column matrix")
            col = {}
            for r, _, v in self.walk_local():
                col[r] = col.get(r, 0) ^ v
            self._column = col
        return self._column


# ------------------------------------------------------------ the loader


def _sections(b):
    out, off = [], 0
    while off < len(b):
        if len(b) - off < SECTION_HEADER_BYTES:
            raise Truncated(f"a section header at byte {off}")
        tag = bytes(b[off : off + 4])
        flags, length = struct.unpack_from("<IQ", b, off + 4)
        if flags != 0:
            raise Reserved("section flags")
        start = off + SECTION_HEADER_BYTES
        end = start + length
        if end > len(b):
            raise SectionOverrun(f"{tag!r}: {length} bytes")
        out.append((tag, bytes(b[start:end])))
        padded = (end + SECTION_ALIGN - 1) & ~(SECTION_ALIGN - 1)
        if any(b[end : min(padded, len(b))]):
            raise Reserved("a section's padding")
        off = padded
    return out


def _records(payload, tag, fmt, size):
    if len(payload) % size != 0:
        raise BadSectionLength(f"{tag!r}: {len(payload)} bytes")
    n = len(payload) // size
    if size == 4:
        return list(struct.unpack(f"<{n}I", payload))
    return [struct.unpack_from(fmt, payload, i * size) for i in range(n)]


class _Strings:
    def __init__(self, sec):
        p = sec
        if len(p) < 8:
            raise BadSectionLength("STRS")
        count, reserved = struct.unpack_from("<II", p, 0)
        if reserved != 0:
            raise Reserved("string table reserved word")
        n = (count + 1) * 4 + 8
        if len(p) < n:
            raise BadSectionLength("STRS")
        self.offsets = struct.unpack_from(f"<{count + 1}I", p, 8)
        self.blob = p[n:]
        if self.offsets[0] != 0 or any(a > b for a, b in zip(self.offsets, self.offsets[1:])):
            raise BadSectionLength("STRS: offsets not ascending from 0")
        if self.offsets[-1] > len(self.blob):
            raise BadSectionLength("STRS: offsets past the blob")

    def get(self, i):
        if i >= len(self.offsets) - 1:
            raise OutOfRange(f"string {i}")
        try:
            return self.blob[self.offsets[i] : self.offsets[i + 1]].decode("utf-8")
        except UnicodeDecodeError:
            raise BadUtf8(f"string {i}") from None


class _Checker:
    """Top-down group assignment and every node's rule (section 5.6); a
    shared node once, its later references assigned the same groups."""

    def __init__(self, nodes, u32s, consts):
        self.nodes, self.u32s, self.consts = nodes, u32s, consts
        self.seen = [None] * len(nodes)
        self.built = [None] * len(nodes)
        self.open = [False] * len(nodes)

    def all_reached(self):
        for i, s in enumerate(self.seen):
            if s is None:
                raise BadNode(i, "a node no matrix reaches")

    def word(self, start, n):
        if start + n > len(self.u32s):
            raise BadRange(f"a node's array: {start}+{n} of {len(self.u32s)}")
        return self.u32s[start : start + n]

    def node(self, i, rows, cols, depth):
        """Checks node i on these groups, returning (built node, (nodes,
        words)) of its expansion."""
        if i >= len(self.nodes):
            raise OutOfRange(f"node {i}")
        if depth > MAX_NODE_DEPTH:
            raise BadNode(i, "a body nested past the format's bound")
        if self.open[i]:
            raise BadNode(i, "a node is its own descendant")
        if self.seen[i] is not None:
            r0, c0, exp = self.seen[i]
            if r0 != rows or c0 != cols:
                raise BadNode(i, "a shared node assigned two different groups")
            return self.built[i], exp
        self.open[i] = True
        built, exp = self.kind(i, self.nodes[i], rows, cols, depth)
        if exp[0] > MAX_EXPANDED_NODES or exp[1] > MAX_EXPANDED_WORDS:
            raise BadNode(i, "a body that expands past the format's bound")
        self.open[i] = False
        self.seen[i] = (rows, cols, exp)
        self.built[i] = built
        return built, exp

    def kind(self, i, rec, rows, cols, depth):
        kind, a, b, c, d, e, f, flags = rec
        rw, cw = sum(rows), sum(cols)
        next_d = depth + 1

        def bad(what):
            raise BadNode(i, what)

        def unused(*fields):
            if any(fields):
                bad("an unused field is not zero")

        def no_flags():
            if flags:
                bad("a flag the kind does not define")

        if kind == KIND_NTT:
            unused(d, e, f)
            no_flags()
            check_ntt(a, b, c, i)
            if rw != b or cw != a:
                bad("an NTT whose groups are not its log_code by log_msg")
            return Ntt(rows, cols, a, b, c, i), (1, 0)
        if kind == KIND_FROB:
            unused(b, c, d, e, f)
            no_flags()
            if depth != 0:
                bad("a Frobenius expansion below a matrix's root")
            if not cols or cols[0] != FROBENIUS_LOG_SLOTS:
                bad("a Frobenius expansion's column block 0 must be seven bits")
            child, exp = self.node(a, rows, cols, next_d)
            return Frob(rows, cols, child), (exp[0] + 1, exp[1])
        if kind == KIND_CSR:
            return self.csr(i, rec, rows, cols, rw, cw)
        if kind == KIND_RUN_LIST:
            unused(c, d, e, f)
            no_flags()
            words = self.word(a, b * 3)
            runs = [(words[3 * j], words[3 * j + 1], words[3 * j + 2]) for j in range(b)]
            _check_runs(i, runs, rw, cw)
            return RunList(rows, cols, runs), (1, len(words))
        if kind == KIND_OUTER:
            unused(e, f)
            no_flags()
            rs, cs = self.word(a, b * 2), self.word(c, d * 2)
            row_set = _check_set(i, rs, rw)
            col_set = _check_set(i, cs, cw)
            return Outer(rows, cols, row_set, col_set), (1, len(rs) + len(cs))
        if kind == KIND_ROT:
            return self.rot(i, rec, rows, cols)
        if kind == KIND_ID:
            unused(a, b, c, d, e, f)
            no_flags()
            if rows != cols:
                bad("an identity on a group that is not square")
            return Id(rows, cols), (1, 0)
        if kind in (KIND_PHI, KIND_DUALS):
            unused(b, c, d, e, f)
            no_flags()
            if a != BUILTIN_WIDTH:
                bad("a builtin at a width the format does not define")
            log = a.bit_length() - 1
            if rw != log or cw != log:
                bad("a builtin whose groups are not log2 of its width")
            if kind == KIND_PHI:
                return Phi(rows, cols, a, phi()), (1, 0)
            return UntwistedDuals(rows, cols, a, untwisted_duals()), (1, 0)
        if kind == KIND_KRON:
            unused(e, f)
            no_flags()
            sr, sc = c, d
            if sr > len(rows) or sc > len(cols):
                bad("a Kronecker split past its groups")
            hi, x = self.node(a, rows[sr:], cols[sc:], next_d)
            lo, y = self.node(b, rows[:sr], cols[:sc], next_d)
            return Kron(rows, cols, hi, lo, sr, sc), (x[0] + y[0] + 1, x[1] + y[1])
        if kind == KIND_SUM:
            unused(c, d, e, f)
            no_flags()
            first_frob = a < len(self.nodes) and self.nodes[a][0] == KIND_FROB
            p, x = self.node(a, rows, cols, depth if depth == 0 and first_frob else next_d)
            q, y = self.node(b, rows, cols, next_d)
            return Sum(rows, cols, p, q), (x[0] + y[0] + 1, x[1] + y[1])
        if kind == KIND_RELABEL:
            unused(e, f)
            no_flags()
            if c + d > len(rows):
                bad("a relabelling past its row group")
            if a >= len(self.nodes):
                raise OutOfRange(f"node {a}")
            if self.nodes[a][0] not in (KIND_RUN_LIST, KIND_ROT):
                bad("a relabelling by a node that is not permutation-like")
            group = rows[c : c + d]
            p, x = self.node(a, group, group, next_d)
            q, y = self.node(b, rows, cols, next_d)
            return Relabel(rows, cols, p, q, c, d), (x[0] + y[0] + 1, x[1] + y[1])
        if kind == KIND_AFFINE:
            unused(c, d, e, f)
            return self.affine(i, rec, rows, cols, rw, cw)
        raise Reserved(f"node kind {kind}")

    def affine(self, i, rec, rows, cols, rw, cw):
        """An Affine node (section 5.2), every rule of validate.rs's but the
        walk's live-state bound (MAX_AFFINE_LIVE), which needs the walk."""
        kind, a, n, c, d, e, f, flags = rec

        def bad(what):
            raise BadNode(i, what)

        if n > MAX_AFFINE_FIELDS:
            bad("an affine map with more fields than the format's bound")
        if flags == 0:
            words = self.word(a, 1 + 4 * n)
            maps = [AffineMap(rw, words[0], [tuple(words[1 + 4 * k : 5 + 4 * k]) for k in range(n)])]
        elif flags == FLAG_PAIR:
            words = self.word(a, 2 + 5 * n)
            fields = [words[2 + 5 * k : 7 + 5 * k] for k in range(n)]
            maps = [AffineMap(rw, words[0], [(g[0], g[1], g[2], g[3]) for g in fields]),
                    AffineMap(cw, words[1], [(g[0], g[1], g[2], g[4]) for g in fields])]
        else:
            bad("a flag the kind does not define")
        if not all(_affine_map_ok(m) for m in maps):
            bad("an affine map that is not an injective box map into its group")
        x = maps[0]
        if flags == 0 and sum(lg for lg, _, _, _ in x.fields) != cw:
            bad("an affine map whose column group is not its box")
        if _affine_packed(maps, flags == 0) > MAX_AFFINE_STATE:
            bad("an affine node whose walk state is past the format's bound")
        return Affine(rows, cols, x, maps[1] if flags else None), (1, len(words))

    def rot(self, i, rec, rows, cols):
        kind, a, b, c, d, e, f, flags = rec

        def bad(what):
            raise BadNode(i, what)

        if c or d or e or f:
            bad("an unused field is not zero")
        if rows != cols:
            bad("a rotation on a group that is not square")
        if a >= len(rows):
            bad("a rotation of a block outside its group")
        w = rows[a]
        if w >= 32:
            bad("a rotation of a block wider than an amount")
        if flags == 0:
            if b >= 1 << w:
                bad("a rotation amount not below the block's size")
            return Rot(rows, cols, a, b, None), (1, 0)
        if flags == FLAG_TABLE:
            others = sum(rows) - w
            if others >= 32:
                bad("a rotation table wider than the pool")
            table = self.word(b, 1 << others)
            if any(s >= 1 << w for s in table):
                bad("a rotation amount not below the block's size")
            if all(s == table[0] for s in table):
                bad("a rotation table of one amount")
            return Rot(rows, cols, a, 0, table), (1, len(table))
        bad("a flag the kind does not define")

    def csr(self, i, rec, rows, cols, rw, cw):
        kind, a, n_rows, c, nnz, e, n_exc, flags = rec

        def bad(what):
            raise BadNode(i, what)

        if rw >= 32:
            bad("a sparse body over more rows than a u32 indexes")
        if flags not in (0, FLAG_DENSE_ROWS):
            bad("a flag the kind does not define")
        dense = flags == FLAG_DENSE_ROWS
        if n_rows == 0 and nnz != 0:
            bad("a sparse body with entries and no rows")
        if dense != (2 * n_rows > 1 << rw):
            bad("the row encoding is not the one the row count forces")
        entries = self.word(c, nnz)
        exceptions = self.word(e, n_exc * 2)
        spans = []
        if dense:
            ptrs = self.word(a, (1 << rw) + 1)
            if ptrs[0] != 0 or ptrs[-1] != nnz or any(p > q for p, q in zip(ptrs, ptrs[1:])):
                bad("the row pointers are not ascending over the entries")
            for j, (p, q) in enumerate(zip(ptrs, ptrs[1:])):
                if p < q:
                    spans.append((j, p, q))
            if len(spans) != n_rows:
                bad("the row count is not the number of nonempty rows")
            words = len(ptrs)
        else:
            pairs = self.word(a, 2 * n_rows + 1)
            last = pairs[2 * n_rows]
            if last != nnz:
                bad("the row table's final start is not the entry count")
            prev, expect = None, 0
            for j in range(n_rows):
                row, start = pairs[2 * j], pairs[2 * j + 1]
                end = pairs[2 * j + 3] if j + 1 < n_rows else last
                if row >= 1 << rw:
                    bad("a row past its group")
                if prev is not None and prev >= row:
                    bad("rows not ascending")
                if start != expect or start >= end:
                    bad("row starts not ascending over the entries")
                prev, expect = row, end
                spans.append((row, start, end))
            words = len(pairs)
        for _, s, t in spans:
            row_cols = entries[s:t]
            if any(p >= q for p, q in zip(row_cols, row_cols[1:])):
                bad("a row's columns are not ascending")
            if row_cols and row_cols[-1] >= 1 << cw:
                bad("a column past its group")
        exc = {}
        prev = None
        for j in range(n_exc):
            k, v = exceptions[2 * j], exceptions[2 * j + 1]
            if k >= nnz:
                bad("an exception past the entries")
            if prev is not None and prev >= k:
                bad("exceptions not ascending")
            prev = k
            if v >= len(self.consts):
                raise OutOfRange(f"constant {v}")
            if self.consts[v] in (0, 1):
                bad("an exception holds the constant zero or one")
            exc[k] = self.consts[v]
        return Csr(rows, cols, spans, entries, exc), (1, words + len(entries) + len(exceptions))


def _check_runs(i, runs, rw, cw):
    prev = None
    for row0, n, col0 in runs:
        if n == 0:
            raise BadNode(i, "an empty run")
        if row0 + n > 1 << rw or col0 + n > 1 << cw:
            raise BadNode(i, "a run past its groups")
        if prev is not None:
            if row0 < prev[0]:
                raise BadNode(i, "runs not ascending and disjoint")
            if row0 == prev[0] and col0 == prev[1]:
                raise BadNode(i, "a run that continues the one before it")
        prev = (row0 + n, col0 + n)


def _check_set(i, words, width):
    if not words:
        raise BadNode(i, "an empty set")
    ranges, prev = [], None
    for j in range(0, len(words), 2):
        lo, hi = words[j], words[j + 1]
        if lo >= hi or hi > 1 << width:
            raise BadNode(i, "a range empty or past its group")
        if prev is not None and lo <= prev:
            raise BadNode(i, "ranges not ascending and non-adjacent")
        prev = hi
        ranges.append((lo, hi))
    return ranges


class CartFile:
    """A validated CART file: its matrices."""

    def __init__(self, matrices, data):
        self.matrices = matrices
        self.data = data

    def digest(self):
        """Plain SHA3-256 over the file."""
        return hashlib.sha3_256(self.data).digest()

    def matrix_named(self, name):
        for m in self.matrices:
            if m.name == name:
                return m
        raise NoMatrix(name)


def load(data: bytes) -> CartFile:
    """Parse and validate one CART file; raises a CartError."""
    secs = _sections(data)
    by_tag = {}
    next_required = 0
    for tag, payload in secs:
        if tag not in REQUIRED_ORDER:
            continue
        idx = REQUIRED_ORDER.index(tag)
        if tag in by_tag:
            raise DuplicateSection(repr(tag))
        if idx != next_required:
            raise SectionOutOfOrder(repr(tag))
        by_tag[tag] = payload
        next_required += 1
    if next_required != len(REQUIRED_ORDER):
        raise MissingSection(repr(REQUIRED_ORDER[next_required]))

    hdr = by_tag[b"HDR "]
    if len(hdr) != 16:
        raise BadSectionLength("HDR ")
    magic, major, minor, n_matrices, reserved = struct.unpack("<4sHHII", hdr)
    if magic != MAGIC:
        raise BadMagic(repr(magic))
    if major != VERSION_MAJOR:
        raise UnsupportedVersion(f"major {major}")
    if reserved != 0:
        raise Reserved("header reserved word")
    strings = _Strings(by_tag[b"STRS"])
    twr = by_tag[b"TWR "]
    if len(twr) != 32 or twr[:16] != F128_MODULUS.to_bytes(16, "little") or any(twr[16:]):
        raise FieldMismatch("the field identification record")

    u32s = _records(by_tag[b"U32S"], b"U32S", "", 4)
    cn = by_tag[b"CNST"]
    if len(cn) % 16:
        raise BadSectionLength("CNST")
    consts = [int.from_bytes(cn[i : i + 16], "little") for i in range(0, len(cn), 16)]
    blocks = [Block(*x) for x in _records(by_tag[b"BLKS"], b"BLKS", "<II", 8)]
    spaces_raw = _records(by_tag[b"SPCE"], b"SPCE", "<IIII", 16)
    repls_raw = _records(by_tag[b"REPL"], b"REPL", "<IIQ", 16)
    nodes = _records(by_tag[b"NODE"], b"NODE", "<8I", 32)
    matrices_raw = _records(by_tag[b"MTRX"], b"MTRX", "<6IQ", 32)

    if n_matrices != len(matrices_raw):
        raise MatrixCountMismatch(f"{n_matrices} in the header, {len(matrices_raw)} in MTRX")

    spaces = []
    for sid, (name, start, length, reserved) in enumerate(spaces_raw):
        if reserved != 0:
            raise Reserved("space reserved word")
        if start + length > len(blocks):
            raise BadRange("space blocks")
        for b in blocks[start : start + length]:
            strings.get(b.name)
        if sum(b.log_size for b in blocks[start : start + length]) > MAX_SPACE_WIDTH:
            raise SpaceTooWide(f"space {sid}")
        strings.get(name)
        spaces.append(blocks[start : start + length])

    # A kind newer than the file's minor (section 3.2): Affine is minor 1.
    for i, rec in enumerate(nodes):
        if rec[0] == KIND_AFFINE and minor < 1:
            raise BadNode(i, "a node kind newer than the file's minor")
    checker = _Checker(nodes, u32s, consts)
    out = []
    for mid, (name, row_space, col_space, root, repl_start, repl_len, reserved) in enumerate(matrices_raw):
        mname = strings.get(name)
        if reserved != 0:
            raise Reserved("matrix reserved word")
        for what, s in (("row space", row_space), ("column space", col_space)):
            if s >= len(spaces):
                raise OutOfRange(f"{what} {s}")
        if repl_start + repl_len > len(repls_raw):
            raise BadRange("replications")
        repls = repls_raw[repl_start : repl_start + repl_len]
        rb, cb = spaces[row_space], spaces[col_space]
        pairs = []
        for r, c, reserved in repls:
            if reserved != 0:
                raise Reserved("replication reserved word")
            if r >= len(rb) or c >= len(cb):
                raise BadRepl("replication names a block the space does not have")
            if any(p == r or q == c for p, q in pairs):
                raise BadRepl("a block may be replicated at most once per side")
            if rb[r].log_size != cb[c].log_size:
                raise BadRepl("paired replication blocks must have equal log_size")
            pairs.append((r, c))
        rows = [rb[k].log_size for k in range(len(rb)) if all(p != k for p, _ in pairs)]
        cols = [cb[k].log_size for k in range(len(cb)) if all(q != k for _, q in pairs)]
        root_node, _ = checker.node(root, rows, cols, 0)
        out.append(Matrix(data, mid, mname, rb, cb, pairs, root_node))
    if not matrices_raw and nodes:
        raise BadNode(0, "a node no matrix reaches")
    checker.all_reached()
    return CartFile(out, data)


class UnknownMatrix(CartError):
    """A content hash no indexed file holds."""


class MisnamedFile(CartError):
    """A file named by a digest that is not its SHA3-256."""


class MatrixStore:
    """Matrices by content hash, a decider's store: the files handed in
    (name, bytes) parsed and validated once, every matrix hashed once, so
    an entry resolves only to a matrix that hashes to it
    (morps_cart::store::MatrixStore). A file whose stem is 64 hex digits is
    checked against the name first; first file wins by name order."""

    def __init__(self, files=()):
        self.by_hash = {}
        for name, data in sorted(files):
            self.add(name, data)

    def add(self, name, data):
        stem = name.rsplit("/", 1)[-1].split(".", 1)[0].lower()
        if len(stem) == 64 and all(c in "0123456789abcdef" for c in stem):
            if hashlib.sha3_256(data).hexdigest() != stem:
                raise MisnamedFile(name)
        f = load(data)
        for m in f.matrices:
            self.by_hash.setdefault(m.content_hash(), m)

    def resolve(self, h):
        try:
            return self.by_hash[h]
        except KeyError:
            raise UnknownMatrix(h.hex()) from None
