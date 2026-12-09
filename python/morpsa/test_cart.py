"""Tests of the CART v5 reader (cart.py), docs/cart-format.md.

python3 -m morpsa.test_cart

Every kind is written by the small builder below, loaded, and held against a
dense table built from the kind's definition (not from the node's own code):
apply, apply_transpose, mle_at and entry, on random instances, then the
loader's refusals one rule at a time, then, when the Rust-written files are
present, every matrix's content hash against the hash its artifact names.
"""

import glob
import hashlib
import os
import random
import struct

from . import artifact as A
from . import cart, f128
from .cart import CartError


# ------------------------------------------------------------ a writer


class Builder:
    """A CART v5 writer, for these tests only."""

    def __init__(self):
        self.strings = [b""]
        self.u32s, self.consts = [], [1]
        self.blocks, self.spaces, self.repls = [], [], []
        self.nodes, self.matrices = [], []

    def s(self, name):
        self.strings.append(name.encode())
        return len(self.strings) - 1

    def space(self, *widths):
        start = len(self.blocks)
        for w in widths:
            self.blocks.append((self.s("b"), w))
        self.spaces.append((self.s("space"), start, len(widths), 0))
        return len(self.spaces) - 1

    def words(self, xs):
        at = len(self.u32s)
        self.u32s.extend(xs)
        return at

    def node(self, kind, a=0, b=0, c=0, d=0, e=0, f=0, flags=0):
        self.nodes.append((kind, a, b, c, d, e, f, flags))
        return len(self.nodes) - 1

    def id(self):
        return self.node(cart.KIND_ID)

    def phi(self, w):
        return self.node(cart.KIND_PHI, a=w)

    def duals(self, w):
        return self.node(cart.KIND_DUALS, a=w)

    def ntt(self, k, n, domain):
        return self.node(cart.KIND_NTT, a=k, b=n, c=domain)

    def frob(self, child):
        return self.node(cart.KIND_FROB, a=child)

    def kron(self, hi, lo, sr, sc):
        return self.node(cart.KIND_KRON, a=hi, b=lo, c=sr, d=sc)

    def sum(self, a, b):
        return self.node(cart.KIND_SUM, a=a, b=b)

    def relabel(self, perm, body, start, length):
        return self.node(cart.KIND_RELABEL, a=perm, b=body, c=start, d=length)

    def rot(self, block, amount):
        return self.node(cart.KIND_ROT, a=block, b=amount)

    def rot_table(self, block, table):
        return self.node(cart.KIND_ROT, a=block, b=self.words(table), flags=cart.FLAG_TABLE)

    def run_list(self, runs):
        at = self.words([x for r in runs for x in r])
        return self.node(cart.KIND_RUN_LIST, a=at, b=len(runs))

    def outer(self, row_set, col_set):
        a = self.words([x for r in row_set for x in r])
        c = self.words([x for r in col_set for x in r])
        return self.node(cart.KIND_OUTER, a=a, b=len(row_set), c=c, d=len(col_set))

    def csr(self, r, rows):
        """`rows`: {row: [(col, value)]}, columns ascending, value 1 or a
        constant."""
        entries, exc = [], []
        spans = []
        for row in sorted(rows):
            spans.append((row, len(entries)))
            for c, v in rows[row]:
                if v != 1:
                    self.consts.append(v)
                    exc.extend([len(entries), len(self.consts) - 1])
                entries.append(c)
        n_rows = len(spans)
        dense = 2 * n_rows > 1 << r
        if dense:
            ptrs = [0] * ((1 << r) + 1)
            at = dict(spans)
            acc = 0
            for row in range(1 << r):
                ptrs[row] = acc
                acc += len(rows.get(row, []))
            ptrs[-1] = acc
            rows_at = self.words(ptrs)
        else:
            rows_at = self.words([x for s in spans for x in s] + [len(entries)])
        entries_at = self.words(entries)
        exc_at = self.words(exc)
        return self.node(cart.KIND_CSR, a=rows_at, b=n_rows, c=entries_at, d=len(entries), e=exc_at, f=len(exc) // 2, flags=cart.FLAG_DENSE_ROWS if dense else 0)

    def affine(self, offsets, fields):
        """A Map for one offset (fields (lg, lo, extent, stride)), a Pair for
        two (fields (lg, lo, extent, stride_a, stride_b))."""
        at = self.words(list(offsets) + [x for f in fields for x in f])
        return self.node(cart.KIND_AFFINE, a=at, b=len(fields), flags=len(offsets) - 1)

    def matrix(self, name, rows, cols, repls, root):
        start = len(self.repls)
        for r, c in repls:
            self.repls.append((r, c, 0))
        self.matrices.append((self.s(name), rows, cols, root, start, len(repls), 0))

    def build(self, patch=None):
        offs, acc = [0], 0
        blob = b""
        for s in self.strings:
            blob += s
            acc += len(s)
            offs.append(acc)
        strs = struct.pack("<II", len(self.strings), 0) + struct.pack(f"<{len(offs)}I", *offs) + blob
        records = {
            # The least minor the kinds need: Affine is minor 1.
            b"HDR ": struct.pack("<4sHHII", b"CART", 5, int(any(n[0] == cart.KIND_AFFINE for n in self.nodes)), len(self.matrices), 0),
            b"STRS": strs,
            b"TWR ": (0x87).to_bytes(16, "little") + b"\0" * 16,
            b"U32S": struct.pack(f"<{len(self.u32s)}I", *self.u32s),
            b"CNST": b"".join(c.to_bytes(16, "little") for c in self.consts),
            b"BLKS": b"".join(struct.pack("<II", *b) for b in self.blocks),
            b"SPCE": b"".join(struct.pack("<IIII", *s) for s in self.spaces),
            b"REPL": b"".join(struct.pack("<IIQ", *r) for r in self.repls),
            b"NODE": b"".join(struct.pack("<8I", *n) for n in self.nodes),
            b"MTRX": b"".join(struct.pack("<6IQ", *m) for m in self.matrices),
        }
        if patch:
            records = patch(records)
        out = bytearray()
        for tag, p in records.items():
            out += struct.pack("<4sIQ", tag, 0, len(p)) + p
            while len(out) % 16:
                out.append(0)
        return bytes(out)


# ------------------------------------------------------------ the reference

SEED = 0x5EED
rng = random.Random(SEED)


def elem():
    return rng.getrandbits(128)


def vec(n):
    return [elem() for _ in range(n)]


def eq_tab(p):
    t = [1]
    for a in p:
        t = [v for v in t] + [0] * len(t)
        n = len(t) // 2
        for i in range(n):
            hi = f128.mul(t[i], a)
            t[i] ^= hi
            t[n + i] = hi
    return t


def dense_of_entries(dense, name, m):
    """Holds m's four operations against the table dense[i][j]."""
    rows, cols = len(dense), len(dense[0])
    assert (m.num_rows, m.num_cols) == (rows, cols), name
    for i in range(rows):
        for j in range(cols):
            assert m.entry(i, j) == dense[i][j], f"{name}: entry ({i}, {j})"
    v = vec(cols)
    got = m.apply(v)
    want = [0] * rows
    for i in range(rows):
        for j in range(cols):
            if dense[i][j]:
                want[i] ^= f128.mul(dense[i][j], v[j])
    assert got == want, f"{name}: apply"
    w = vec(rows)
    got = m.apply_transpose(w)
    want = [0] * cols
    for j in range(cols):
        for i in range(rows):
            if dense[i][j]:
                want[j] ^= f128.mul(dense[i][j], w[i])
    assert got == want, f"{name}: apply_transpose"
    x, y = vec(m.row_width), vec(m.col_width)
    ex, ey = eq_tab(x), eq_tab(y)
    want = 0
    for i in range(rows):
        for j in range(cols):
            if dense[i][j]:
                want ^= f128.mul(f128.mul(ex[i], ey[j]), dense[i][j])
    assert m.mle_at(x, y) == want, f"{name}: mle_at"


def tensor(a, b):
    """a (x) b, b on the low index."""
    out = [[0] * (len(a[0]) * len(b[0])) for _ in range(len(a) * len(b))]
    for ia, ra in enumerate(a):
        for ib, rb in enumerate(b):
            for ja, x in enumerate(ra):
                for jb, y in enumerate(rb):
                    out[ia * len(b) + ib][ja * len(b[0]) + jb] = f128.mul(x, y)
    return out


def mat_add(a, b):
    return [[x ^ y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def zeros(r, c):
    return [[0] * c for _ in range(r)]


def identity(n):
    return [[1 if i == j else 0 for j in range(n)] for i in range(n)]


def from_runs(r, c, runs):
    d = zeros(r, c)
    for row0, n, col0 in runs:
        for i in range(n):
            d[row0 + i][col0 + i] = 1
    return d


def indicator(n, ranges):
    return [1 if any(lo <= i < hi for lo, hi in ranges) else 0 for i in range(n)]


def from_outer(r, c, rs, cs):
    a, b = indicator(r, rs), indicator(c, cs)
    return [[a[i] & b[j] for j in range(c)] for i in range(r)]


def from_rot(widths, block, amounts):
    """out[(t, z)] = in[(t, z - s_t)]: entry (i, j) is 1 where j reads."""
    total = sum(widths)
    off = sum(widths[:block])
    w = widths[block]
    mask = (1 << w) - 1
    d = zeros(1 << total, 1 << total)
    for i in range(1 << total):
        z = (i >> off) & mask
        t = (i & ((1 << off) - 1)) | ((i >> (off + w)) << off)
        s = amounts[t] if isinstance(amounts, list) else amounts
        j = (i & ~(mask << off)) | (((z - s) & mask) << off)
        d[i][j] = 1
    return d


def phi_ref():
    w = 128
    out = zeros(w, w)
    for u in range(w):
        b = 1
        for _ in range(u):
            b = f128.mul(b, 2)  # x
        for k in range(w):
            out[k][u] = b
            b = f128.mul(b, b)
    return out


def trace(z):
    acc, cur = 0, z
    for _ in range(128):
        acc ^= cur
        cur = f128.mul(cur, cur)
    return acc


def duals_ref():
    """(beta_u^v)^(2^(128-i)) by the defining property: the dual element's
    trace form against the basis, checked, then squared up."""
    w = 128
    table = cart.dual_basis()
    basis = cart.packing_basis()
    for u in range(w):
        for v in {0, 1, u, (u + 7) % w, w - 1}:
            assert trace(f128.mul(table[u], basis[v])) == (1 if u == v else 0), "dual basis"
    out = zeros(w, w)
    for u, d in enumerate(table):
        chain, cur = [], d
        for _ in range(128):
            chain.append(cur)
            cur = f128.mul(cur, cur)
        for i in range(w):
            out[i][u] = chain[(128 - i) % 128]
    return out


def ntt_ref(k, n, domain):
    """E[j, i] = prod_{t in i} W^_t(w_j) from the subspace polynomials, by
    the product over the span (no butterflies, no tables)."""
    basis = []
    cur = 1
    for _ in range(n):
        basis.append(cur)
        cur = f128.mul(cur, 2)  # x
    u0 = 1 << 64 if domain == 0 else 0

    def w(t, x):
        # W_t(x) = prod over span(beta_0..beta_{t-1}) of (x - v).
        acc = 1
        for s in range(1 << t):
            acc = f128.mul(acc, x ^ _span(basis[:t], s))
        return acc

    def inv(a):
        return cart._inv(a)

    point = lambda j: u0 ^ _span(basis, j)  # noqa: E731
    norm = [inv(w(t, basis[t])) for t in range(n)]
    out = zeros(1 << n, 1 << k)
    for j in range(1 << n):
        x = point(j)
        ws = [f128.mul(w(t, x), norm[t]) for t in range(n)]
        for i in range(1 << k):
            acc = 1
            for t in range(n):
                if (i >> t) & 1:
                    acc = f128.mul(acc, ws[t])
            out[j][i] = acc
    return out


def _span(basis, j):
    v = 0
    for c in range(len(basis)):
        if (j >> c) & 1:
            v ^= basis[c]
    return v


def rand_csr(r, c, density):
    rows = {}
    for i in range(1 << r):
        cols = sorted(rng.sample(range(1 << c), rng.randint(0, 1 << min(c, 3)))) if rng.random() < density else []
        if cols:
            rows[i] = [(j, 1 if rng.random() < 0.5 else elem() | 2) for j in cols]
    return rows


def dense_csr(r, c, rows):
    d = zeros(1 << r, 1 << c)
    for i, entries in rows.items():
        for j, v in entries:
            d[i][j] = v
    return d


def load_one(b, name="m"):
    return cart.load(b.build()).matrix_named(name)


# ------------------------------------------------------------ the kinds


def test_terminals():
    b = Builder()
    s = b.space(3, 2)
    b.matrix("id", s, s, [], b.id())
    dense_of_entries(identity(32), "Id", load_one(b, "id"))

    b = Builder()
    r, c = b.space(4), b.space(3)
    runs = [(1, 3, 2), (6, 2, 0), (10, 1, 7)]
    b.matrix("m", r, c, [], b.run_list(runs))
    dense_of_entries(from_runs(16, 8, runs), "RunList", load_one(b))

    b = Builder()
    r, c = b.space(4), b.space(4)
    aligned = [(0, 4, 8), (8, 4, 0)]
    b.matrix("m", r, c, [], b.run_list(aligned))
    dense_of_entries(from_runs(16, 16, aligned), "RunList aligned", load_one(b))

    b = Builder()
    r, c = b.space(4), b.space(3)
    rs, cs = [(1, 3), (9, 12)], [(0, 2), (5, 8)]
    b.matrix("m", r, c, [], b.outer(rs, cs))
    dense_of_entries(from_outer(16, 8, rs, cs), "Outer", load_one(b))

    b = Builder()
    r, c = b.space(3, 2), b.space(3, 2)
    b.matrix("m", r, c, [], b.rot(0, 5))
    dense_of_entries(from_rot([3, 2], 0, 5), "Rot constant", load_one(b))

    b = Builder()
    r, c = b.space(2, 3), b.space(2, 3)
    table = [3, 0, 7, 1]
    b.matrix("m", r, c, [], b.rot_table(1, table))
    dense_of_entries(from_rot([2, 3], 1, table), "Rot table", load_one(b))

    for density in (0.3, 0.9):
        b = Builder()
        r, c = b.space(4), b.space(5)
        rows = rand_csr(4, 5, density)
        b.matrix("m", r, c, [], b.csr(4, rows))
        dense_of_entries(dense_csr(4, 5, rows), f"Csr {density}", load_one(b))
    b = Builder()
    r, c = b.space(3), b.space(3)
    b.matrix("m", r, c, [], b.csr(3, {}))
    dense_of_entries(zeros(8, 8), "Csr empty", load_one(b))


def test_builtins():
    b = Builder()
    r = b.space(7)
    b.matrix("phi", r, r, [], b.phi(128))
    dense_of_entries(phi_ref(), "Phi 128", load_one(b, "phi"))
    b = Builder()
    r = b.space(7)
    b.matrix("d", r, r, [], b.duals(128))
    dense_of_entries(duals_ref(), "Duals 128", load_one(b, "d"))
    # The retired widths 32 and 64 are refused, at groups of their log2.
    for w, log in ((32, 5), (64, 6)):
        for name, node in (("Phi", Builder.phi), ("Duals", Builder.duals)):
            b = Builder()
            r = b.space(log)
            b.matrix("m", r, r, [], node(b, w))
            must_refuse(f"{name} at width {w}", b, cart.BadNode)
    for domain, (k, n) in [(0, (2, 4)), (1, (3, 4)), (0, (0, 3))]:
        b = Builder()
        r, c = b.space(n), b.space(k)
        b.matrix("e", r, c, [], b.ntt(k, n, domain))
        dense_of_entries(ntt_ref(k, n, domain), f"Ntt k={k} n={n} d={domain}", load_one(b, "e"))
    # Domains 2 and 3, the retired subfield cosets, are unknown domains.
    for domain, (k, n) in [(2, (2, 4)), (3, (3, 5))]:
        b = Builder()
        r, c = b.space(n), b.space(k)
        b.matrix("e", r, c, [], b.ntt(k, n, domain))
        must_refuse(f"an NTT over domain {domain}", b, cart.BadNode)


def test_code_at():
    """code.at's rows equal the matrix's product at every position, for
    messages up to the columns (zero-extended), on both domains, replicated
    and not, and at the deployed pcs.encode shapes (10, 15) and (11, 16) at
    sampled positions; and a body without a row of its own (Csr) by its
    entries."""
    for domain, (k, n) in [(0, (0, 0)), (0, (2, 4)), (1, (3, 5)), (0, (0, 3)), (1, (4, 4))]:
        b = Builder()
        r, c = b.space(n), b.space(k)
        b.matrix("e", r, c, [], b.ntt(k, n, domain))
        m = load_one(b, "e")
        for ln in sorted({0, 1, (1 << k) // 2 + 1, 1 << k}):
            ln = min(ln, 1 << k)
            v = vec(ln)
            want = m.apply(v + [0] * ((1 << k) - ln))
            assert m.code_at(v, range(1 << n)) == want, f"Ntt k={k} n={n} d={domain} len {ln}"
    b = Builder()
    r, c = b.space(2, 4), b.space(2, 2)
    b.matrix("e", r, c, [(0, 0)], b.ntt(2, 4, 0))
    m = load_one(b, "e")
    v = vec(m.num_cols - 3)
    assert m.code_at(v, range(m.num_rows)) == m.apply(v + [0] * 3), "a replicated Ntt"
    for k, n in [(10, 15), (11, 16)]:
        b = Builder()
        r, c = b.space(n), b.space(k)
        b.matrix("e", r, c, [], b.ntt(k, n, 0))
        m = load_one(b, "e")
        v = vec((1 << k) - 5)
        want = m.apply(v + [0] * 5)
        ps = [0, 1, (1 << k) - 1, 1 << k, (1 << n) - 1] + list(range(3, 1 << n, 4099))
        assert m.code_at(v, ps) == [want[p] for p in ps], f"Ntt k={k} n={n}"
    b = Builder()
    r, c = b.space(2), b.space(2)
    b.matrix("m", r, c, [], b.csr(2, {0: [(0, 1), (3, 5)], 2: [(1, 2)], 3: [(2, 1)]}))
    m = load_one(b, "m")
    v = vec(3)
    assert m.code_at(v, range(4)) == m.apply(v + [0]), "a Csr body by its entries"


def test_composites():
    # Kron: A (hi) on the rest, B (lo) on the low split blocks.
    b = Builder()
    r, c = b.space(2, 1), b.space(1, 2)
    lo_rows = rand_csr(2, 1, 0.8)
    hi_runs = [(0, 1, 1), (1, 1, 3)]
    lo = b.csr(2, lo_rows)
    hi = b.run_list(hi_runs)
    b.matrix("m", r, c, [], b.kron(hi, lo, 1, 1))
    dense_of_entries(tensor(from_runs(2, 4, hi_runs), dense_csr(2, 1, lo_rows)), "Kron", load_one(b))

    b = Builder()
    r, c = b.space(3), b.space(3)
    runs, rows = [(0, 3, 1)], rand_csr(3, 3, 0.7)
    b.matrix("m", r, c, [], b.sum(b.run_list(runs), b.csr(3, rows)))
    dense_of_entries(mat_add(from_runs(8, 8, runs), dense_csr(3, 3, rows)), "Sum", load_one(b))

    # Relabel: P B, P on row blocks; B a sparse body, P a RunList permutation.
    b = Builder()
    r, c = b.space(2, 2), b.space(3)
    rows = rand_csr(4, 3, 0.8)
    perm = [(0, 1, 2), (1, 1, 0), (2, 1, 3), (3, 1, 1)]
    b.matrix("m", r, c, [], b.relabel(b.run_list(perm), b.csr(4, rows), 1, 1))
    body = dense_csr(4, 3, rows)
    d = zeros(16, 8)
    for i in range(16):
        sub = i >> 2
        src = next(col0 for row0, n, col0 in perm if row0 == sub)
        for j in range(8):
            d[i][j] = body[(i & 3) | (src << 2)][j]
    dense_of_entries(d, "Relabel RunList", load_one(b))

    b = Builder()
    r, c = b.space(2, 2), b.space(2, 2)
    rows = rand_csr(4, 4, 0.5)
    b.matrix("m", r, c, [], b.relabel(b.rot(0, 1), b.csr(4, rows), 0, 1))
    body = dense_csr(4, 4, rows)
    d = zeros(16, 16)
    for i in range(16):
        for j in range(16):
            src = (i & 12) | (((i & 3) - 1) & 3)
            d[i][j] = body[src][j]
    dense_of_entries(d, "Relabel Rot", load_one(b))


def test_frob_and_repl():
    # Frob: B (I (x) Phi_128), B a Csr on (cell, power) columns.
    b = Builder()
    r, c = b.space(2), b.space(7, 1)
    rows = {0: [(0, 1), (130, elem() | 2)], 3: [(5, 1), (127, 1), (200, elem() | 2)]}
    b.matrix("f", r, c, [], b.frob(b.csr(2, rows)))
    t = phi_ref()
    d = zeros(4, 256)
    for i, entries in rows.items():
        for col, v in entries:
            cell, k = col >> 7, col & 127
            for u in range(128):
                d[i][(cell << 7) | u] ^= f128.mul(v, t[k][u])
    dense_of_entries(d, "Frob Csr", load_one(b, "f"))

    # A Frob over a composite child.
    b = Builder()
    r, c = b.space(1), b.space(7, 1)
    lo_rows = {0: [(0, 1)], 1: [(3, 1)]}
    child = b.sum(b.csr(1, lo_rows), b.csr(1, {0: [(128, 1)]}))
    b.matrix("f", r, c, [], b.frob(child))
    d = zeros(2, 256)
    for i, col in ((0, 0), (1, 3), (0, 128)):
        cell, k = col >> 7, col & 127
        for u in range(128):
            d[i][(cell << 7) | u] ^= t[k][u]
    dense_of_entries(d, "Frob composite", load_one(b, "f"))

    # Replication: row block 0 pairs with column block 1.
    b = Builder()
    r, c = b.space(2, 2), b.space(3, 2)
    body = rand_csr(2, 3, 0.9)
    b.matrix("m", r, c, [(0, 1)], b.csr(2, body))
    bd = dense_csr(2, 3, body)
    d = zeros(16, 32)
    for inst in range(4):
        for i in range(4):
            for j in range(8):
                d[inst | (i << 2)][j | (inst << 3)] = bd[i][j]
    dense_of_entries(d, "Repl", load_one(b))

    # Two replication pairs, local blocks between them.
    b = Builder()
    r, c = b.space(1, 2, 1), b.space(1, 2, 1)
    body_runs = [(0, 2, 1), (3, 1, 0)]
    b.matrix("m", r, c, [(2, 0), (0, 2)], b.run_list(body_runs))
    bd = from_runs(4, 4, body_runs)
    d = zeros(16, 16)
    for a in range(2):
        for bb in range(2):
            for i in range(4):
                for j in range(4):
                    row = (a << 3) | (i << 1) | bb
                    col = a | (j << 1) | (bb << 3)
                    d[row][col] = bd[i][j]
    dense_of_entries(d, "Repl twice", load_one(b))


def test_round_trip():
    """A file loads to the same canonical bytes and hash however its pools
    are laid out: names, pool ids and reused nodes do not move the hash."""
    b1 = Builder()
    r, c = b1.space(3), b1.space(3)
    runs = [(0, 2, 3)]
    b1.matrix("a", r, c, [], b1.sum(b1.run_list(runs), b1.id()))
    b2 = Builder()
    r, c = b2.space(3), b2.space(3)
    # Another name, the operands of the Sum swapped, an extra string.
    b2.s("noise")
    b2.matrix("b", r, c, [], b2.sum(b2.id(), b2.run_list(runs)))
    m1, m2 = cart.load(b1.build()).matrix_named("a"), cart.load(b2.build()).matrix_named("b")
    assert m1.canonical_bytes() == m2.canonical_bytes(), "canonical bytes follow the expression, not the pools"
    assert m1.content_hash() == m2.content_hash()
    assert hashlib.sha3_256(cart.HASH_DOMAIN + m1.canonical_bytes()).digest() == m1.content_hash()

    # A shared node is storage: the same bytes as two copies.
    b3 = Builder()
    r, c = b3.space(3), b3.space(3)
    shared = b3.id()
    b3.matrix("s", r, c, [], b3.sum(shared, shared))
    b4 = Builder()
    r, c = b4.space(3), b4.space(3)
    b4.matrix("s", r, c, [], b4.sum(b4.id(), b4.id()))
    assert cart.load(b3.build()).matrix_named("s").content_hash() == cart.load(b4.build()).matrix_named("s").content_hash()

    # The dense-rows flag is storage.
    b5 = Builder()
    r, c = b5.space(2), b5.space(2)
    rows = {0: [(1, 1)], 1: [(0, 1)], 2: [(2, 1)]}
    b5.matrix("m", r, c, [], b5.csr(2, rows))
    f = cart.load(b5.build())
    assert f.digest() == hashlib.sha3_256(f.data).digest(), "the file digest is plain SHA3-256"


def must_refuse(what, b_or_bytes, exc=CartError):
    data = b_or_bytes.build() if isinstance(b_or_bytes, Builder) else b_or_bytes
    try:
        cart.load(data)
    except exc:
        return
    except Exception as e:  # noqa: BLE001
        raise AssertionError(f"{what}: refused untyped: {e!r}") from None
    raise AssertionError(f"{what}: accepted")


def small():
    b = Builder()
    r, c = b.space(3), b.space(3)
    return b, r, c


def test_refusals():
    # Framing.
    b, r, c = small()
    b.matrix("m", r, c, [], b.id())
    good = b.build()
    must_refuse("cut in a section header", good[:7], cart.Truncated)
    must_refuse("cut in a section", good[:30], cart.SectionOverrun)
    bad = bytearray(good)
    bad[4] = 1
    must_refuse("section flags", bytes(bad), cart.Reserved)
    bad = bytearray(good)
    bad[16 + 12] = 1  # the header record's reserved word
    must_refuse("reserved header word", bytes(bad), cart.Reserved)

    def patched(p):
        return Builder.build(b, patch=p)

    must_refuse("bad magic", patched(lambda s: {**s, b"HDR ": struct.pack("<4sHHII", b"CARX", 5, 0, 1, 0)}), cart.BadMagic)
    must_refuse("major 4", patched(lambda s: {**s, b"HDR ": struct.pack("<4sHHII", b"CART", 4, 0, 1, 0)}), cart.UnsupportedVersion)
    must_refuse("n_matrices", patched(lambda s: {**s, b"HDR ": struct.pack("<4sHHII", b"CART", 5, 0, 2, 0)}), cart.MatrixCountMismatch)
    must_refuse("field", patched(lambda s: {**s, b"TWR ": (0x89).to_bytes(16, "little") + b"\0" * 16}), cart.FieldMismatch)
    must_refuse("a torn u32 pool", patched(lambda s: {**s, b"U32S": b"\0\0\0"}), cart.BadSectionLength)

    def reorder(s):
        items = list(s.items())
        items[1], items[2] = items[2], items[1]
        return dict(items)

    must_refuse("sections out of order", patched(reorder), cart.SectionOutOfOrder)

    def drop(s):
        d = dict(s)
        d.pop(b"MTRX")
        return d

    must_refuse("a missing section", patched(drop), cart.MissingSection)
    # Nonzero padding between sections.
    bad = bytearray(good)
    # HDR is 16 bytes (aligned) so no padding; STRS payload is unaligned.
    tag_at = good.find(b"STRS")
    length = struct.unpack_from("<Q", good, tag_at + 8)[0]
    end = tag_at + 16 + length
    if end % 16:
        bad[end] = 0xFF
        must_refuse("nonzero padding", bytes(bad), cart.Reserved)

    # Spaces, matrices, replication.
    b = Builder()
    r = b.space(40, 30)
    b.matrix("w", r, r, [], b.id())
    must_refuse("a 70-bit space", b, cart.SpaceTooWide)
    b, r, c = small()
    b.matrix("m", 5, c, [], b.id())
    must_refuse("a row space past the pool", b, cart.OutOfRange)
    b = Builder()
    r, c = b.space(2, 2), b.space(3, 2)
    b.matrix("m", r, c, [(0, 0)], b.csr(2, {}))
    must_refuse("replication of unequal widths", b, cart.BadRepl)
    b = Builder()
    r, c = b.space(1, 1), b.space(1, 1)
    b.matrix("m", r, c, [(0, 0), (0, 1)], b.id())
    must_refuse("a block replicated twice", b, cart.BadRepl)

    # Nodes: each rule of section 5.
    node = cart.BadNode

    def one(mutate, what, exc=node):
        b, r, c = small()
        b.matrix("m", r, c, [], mutate(b))
        must_refuse(what, b, exc)

    one(lambda b: b.node(99), "an unknown kind", cart.Reserved)
    one(lambda b: b.node(cart.KIND_ID, a=1), "an unused field")
    one(lambda b: b.node(cart.KIND_ID, flags=1), "an undefined flag")
    one(lambda b: b.node(cart.KIND_RUN_LIST, a=0, b=1), "a run list past the pool", cart.BadRange)
    one(lambda b: b.run_list([(0, 0, 0)]), "an empty run")
    one(lambda b: b.run_list([(0, 2, 7)]), "a run past its column group")
    one(lambda b: b.run_list([(4, 2, 0), (1, 1, 0)]), "runs not ascending")
    one(lambda b: b.run_list([(0, 2, 0), (2, 2, 2)]), "a non-maximal run")
    one(lambda b: b.outer([], [(0, 1)]), "an empty set")
    one(lambda b: b.outer([(1, 1)], [(0, 1)]), "an empty range")
    one(lambda b: b.outer([(0, 2), (2, 4)], [(0, 1)]), "adjacent ranges")
    one(lambda b: b.outer([(0, 9)], [(0, 1)]), "a range past its group")
    one(lambda b: b.rot(2, 0), "a rotation of a block outside the group")
    one(lambda b: b.rot(0, 9), "an amount past the block")
    one(lambda b: b.node(cart.KIND_PHI, a=7), "a builtin of an unknown width")
    one(lambda b: b.ntt(1, 9, 0), "an NTT off its groups")
    one(lambda b: b.ntt(9, 3, 0), "log_msg past log_code")
    one(lambda b: b.node(cart.KIND_NTT, a=1, b=3, c=9), "an unknown domain")
    one(lambda b: b.frob(b.id()), "a Frob without a seven-bit column block")
    one(lambda b: b.kron(b.id(), b.id(), 5, 0), "a Kronecker split past the groups")
    one(lambda b: b.relabel(b.id(), b.id(), 0, 1), "a relabel by a non permutation")
    one(lambda b: b.relabel(b.rot(0, 1), b.id(), 1, 1), "a relabel past its row group")
    one(lambda b: b.csr(3, {0: [(9, 1)]}), "a column past its group")

    def unsorted_csr(b):
        at = b.words([0, 0] + [2])
        ents = b.words([2, 1])
        return b.node(cart.KIND_CSR, a=at, b=1, c=ents, d=2)

    one(unsorted_csr, "a row's columns not ascending")

    def wrong_flag(b):
        at = b.words([0, 0, 1])
        ents = b.words([2])
        return b.node(cart.KIND_CSR, a=at, b=1, c=ents, d=1, flags=cart.FLAG_DENSE_ROWS)

    one(wrong_flag, "DENSE_ROWS the row count does not force")

    def exc_one(b):
        at = b.words([0, 0, 1])
        ents = b.words([2])
        ex = b.words([0, 0])  # constant id 0 is the field's one
        return b.node(cart.KIND_CSR, a=at, b=1, c=ents, d=1, e=ex, f=1)

    one(exc_one, "an exception of the constant one")

    # A Rot table of one amount is the constant's encoding.
    b = Builder()
    r = b.space(1, 2)
    b.matrix("m", r, r, [], b.rot_table(1, [1, 1]))
    must_refuse("a table of one amount", b, node)

    # Frob below a root: a root Sum's first term may be one, its second not.
    b = Builder()
    r, c = b.space(0), b.space(7)
    b.matrix("m", r, c, [], b.sum(b.csr(0, {}), b.frob(b.csr(0, {}))))
    must_refuse("Frob below a root", b, node)

    # Sharing: two different groups.
    b = Builder()
    r, c = b.space(1, 2), b.space(1, 2)
    shared = b.id()
    b.matrix("m", r, c, [], b.kron(shared, shared, 1, 1))
    must_refuse("a shared node assigned two groups", b, node)

    # A cycle.
    b, r, c = small()
    b.nodes.append((cart.KIND_SUM, 0, 0, 0, 0, 0, 0, 0))
    b.matrix("m", r, c, [], 0)
    must_refuse("a node its own descendant", b, node)

    # An unreached node.
    b, r, c = small()
    b.id()
    b.matrix("m", r, c, [], b.id())
    must_refuse("a node no matrix reaches", b, node)

    # The depth and expansion bounds.
    b, r, c = small()
    n = b.id()
    for _ in range(300):
        n = b.sum(n, b.id())
    b.matrix("m", r, c, [], n)
    must_refuse("a body past depth 256", b, node)
    b, r, c = small()
    n = b.id()
    for _ in range(40):
        n = b.sum(n, n)
    b.matrix("m", r, c, [], n)
    must_refuse("a body that expands past the bound", b, node)

    # A body's expansion in words, counted once per reference.
    b, r, c = small()
    leaf = b.run_list([(i, 1, 0) for i in range(0, 8, 2)])
    n = leaf
    for _ in range(25):
        n = b.sum(n, n)
    b.matrix("m", r, c, [], n)
    must_refuse("words past the expansion bound", b, node)


def from_affine(r, c, offsets, fields):
    """The definition of section 5.2: every box point x, idx(x) = offset +
    sum stride_f x_f, Map's column the box's local index."""
    import itertools

    d = zeros(1 << r, 1 << c)
    for x in itertools.product(*[range(f[1], f[2]) for f in fields]):
        row = offsets[0] + sum(f[3] * v for f, v in zip(fields, x))
        if len(offsets) == 1:
            col, shift = 0, 0
            for f, v in zip(fields, x):
                col |= v << shift
                shift += f[0]
        else:
            col = offsets[1] + sum(f[4] * v for f, v in zip(fields, x))
        d[row][col] ^= 1
    return d


def test_affine():
    """Kind 13 against its definition, both forms, a Sum, under a Kron and
    replicated; the minor rule; the refusals Python makes."""
    cases = [
        ("Map", 5, 5, [3], [(2, 1, 3, 9), (3, 0, 5, 1)]),
        ("Pair one map", 5, 5, [1, 7], [(2, 0, 3, 1, 1), (2, 0, 3, 4, 4)]),
        ("Pair two maps", 5, 5, [0, 2], [(2, 0, 3, 1, 3), (2, 0, 3, 5, 1)]),
    ]
    for name, r, c, offsets, fields in cases:
        b = Builder()
        b.matrix("m", b.space(r), b.space(c), [], b.affine(offsets, fields))
        dense_of_entries(from_affine(r, c, offsets, fields), name, load_one(b))
    b = Builder()
    x, y = b.affine(*cases[1][3:]), b.affine(*cases[2][3:])
    b.matrix("m", b.space(5), b.space(5), [], b.sum(x, y))
    dense_of_entries(mat_add(from_affine(5, 5, *cases[1][3:]), from_affine(5, 5, *cases[2][3:])), "Sum", load_one(b))
    b = Builder()
    lo, hi = b.affine(*cases[0][3:]), b.run_list([(0, 1, 1), (1, 1, 0)])
    b.matrix("m", b.space(5, 1), b.space(5, 1), [], b.kron(hi, lo, 1, 1))
    dense_of_entries(tensor(from_runs(2, 2, [(0, 1, 1), (1, 1, 0)]), from_affine(5, 5, *cases[0][3:])), "Kron", load_one(b))
    b = Builder()
    b.matrix("m", b.space(1, 5), b.space(1, 5), [(0, 0)], b.affine(*cases[2][3:]))
    dense_of_entries(tensor(from_affine(5, 5, *cases[2][3:]), identity(2)), "replicated", load_one(b))

    node = cart.BadNode
    for what, offsets, fields, cw in [
        ("a zero stride", [3], [(2, 1, 3, 0), (3, 0, 5, 1)], 5),
        ("an empty range", [3], [(2, 3, 3, 9), (3, 0, 5, 1)], 5),
        ("an extent past 2^lg", [3], [(2, 1, 5, 9), (3, 0, 5, 1)], 5),
        ("the top corner past the group", [30], [(2, 1, 3, 9), (3, 0, 5, 1)], 5),
        ("not injective", [3], [(2, 1, 3, 2), (3, 0, 5, 1)], 5),
        ("a column group that is not the box", [3], [(2, 1, 3, 9), (3, 0, 5, 1)], 4),
        ("17 fields", [0], [(1, 0, 1, 1 << k) for k in range(17)], 17),
    ]:
        b = Builder()
        b.matrix("m", b.space(5), b.space(cw), [], b.affine(offsets, fields))
        must_refuse(what, b, node)
    b = Builder()
    b.matrix("m", b.space(5), b.space(5), [], b.affine(*cases[0][3:]))
    data = bytearray(b.build())
    data[16 + 6 : 16 + 8] = b"\0\0"
    must_refuse("a kind-13 node in a minor-0 file", bytes(data), node)


def test_affine_fixtures():
    """Rust's values on the Affine files emit_affine_fixtures wrote: the
    content hash, the local entries, the MLE at random points, and the
    refusals (BadNode's text, or BadRange); and G at S and S2 when the
    measurement wrote it. Skips when absent."""
    d = os.path.join(os.path.dirname(__file__), "..", "fixtures", "affine")
    # expected_g.tsv: G at S and S2, from morps-snark/examples/unpack_affine.rs.
    indexes = [os.path.join(d, n) for n in ("expected.tsv", "expected_g.tsv") if os.path.exists(os.path.join(d, n))]
    if not indexes:
        print("  affine fixtures: absent, skipped (cargo run --release -p morps-cart --example emit_affine_fixtures)")
        return
    counts = {}
    load = lambda f: cart.load(open(os.path.join(d, f), "rb").read())  # noqa: E731
    for line in (ln for index in indexes for ln in open(index).read().splitlines()):
        if not line:
            continue
        kind, f, *rest = line.split("\t")
        counts[kind] = counts.get(kind, 0) + 1
        if kind == "ok":
            m = load(f).matrix_named(rest[0])
            assert m.content_hash().hex() == rest[1], f"{f}: content hash"
            want = sorted(tuple(map(int, e.split(":"))) for e in rest[2].split(",")) if rest[2] else []
            assert sorted((i, j) for i, j, _ in m.walk_local()) == want, f"{f}: entries"
        elif kind == "mle":
            m = load(f).matrix_named(rest[0])
            x, y = ([int(h, 16) for h in p.split(",")] for p in rest[1:3])
            assert m.mle_at(x, y) == int(rest[3], 16), f"{f}: mle"
        elif kind == "bad":
            try:
                load(f)
            except cart.BadNode as e:
                assert e.what == rest[0], f"{f}: refused as {e.what!r}, Rust {rest[0]!r}"
            except cart.BadRange:
                assert rest[0] == "BadRange", f"{f}: BadRange, Rust {rest[0]!r}"
            else:
                raise AssertionError(f"{f}: accepted, Rust refuses: {rest[0]}")
        elif kind == "rust-only":
            # The walk's live-state bound needs the walk;
            # python/README.md records the difference.
            load(f)
        else:
            raise AssertionError(f"unknown line kind {kind}")
    print(f"  affine fixtures: {counts}")


def test_production_files():
    """Every matrix in the Rust-written files hashes to the hash an artifact
    names, and every table entry resolves. Skips when the files are absent."""
    root = os.path.join(os.path.dirname(__file__), "..", "fixtures")
    dirs = [os.path.join(root, d) for d in ("proofs", "clear") if os.path.isdir(os.path.join(root, d))]
    n_tables = 0
    for d in dirs:
        by_hash = {}
        for f in sorted(glob.glob(os.path.join(d, "*.cart"))):
            data = open(f, "rb").read()
            assert hashlib.sha3_256(data).hexdigest() == os.path.basename(f)[:-5], f"{f}: the file digest is its name"
            for m in cart.load(data).matrices:
                by_hash[m.content_hash()] = m
        for f in sorted(glob.glob(os.path.join(d, "*.morpsa"))):
            art = A.decode(open(f, "rb").read())
            for h in list(art.matrices) + list(art.deferred):
                assert h in by_hash, f"{f}: {h.hex()} resolves in its directory"
                n_tables += 1
    print(f"  production files: {n_tables} table entries resolved" if dirs else "  production files: absent, skipped")


def main():
    for t in (test_terminals, test_builtins, test_code_at, test_composites, test_frob_and_repl, test_round_trip, test_refusals, test_affine, test_affine_fixtures, test_production_files):
        t()
        print(f"  ok {t.__name__}")
    print("test_cart: all passed")


if __name__ == "__main__":
    main()
