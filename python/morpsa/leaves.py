"""The leaf registry, per docs/verifier-artifact-format.md section 7;
the retired ids, never reused, are its section 7.2.

Reference definitions: keccak-gkr.tex (eq:ptilde, sections 4-6) with
the Rust implementations (morps-iop/src/{weight,witness}.rs,
morps-core/src/{mle,sym,linrows}.rs) as the executable reference.

Every registered id is implemented here: `core.linear_map`,
`level.matrix_mle`, `level.coeff_mle`, `level.sent_mle`,
`keccak.fixed_contract` and the opening's `pcs.row_mle`. A matrix's leaf reads its CART file (`MatrixMle`, `LinearMap`,
`FixedContract`), the matrix named by the call's reference; the file is
resolved by content hash in a `cart.MatrixStore`.

Bit order, one convention (docs/design.md section 3): a point is
LSB-first -- slot k of the vector is bit k of the table index.
"""

from . import cart, f128


def eq_table(point):
    """The multilinear eq table over the input point, LSB-first:
    tab[j] = prod_k (point[k] if bit k of j else 1 + point[k]) --
    morps_field::eq_table. Each coordinate is folded in on top of
    the table so far, so point[0] splits adjacent pairs."""
    return cart.eq_table(point)


def eq_ip(a, b):
    """The eq inner product in closed form, char 2:
    eq(a, b) = prod_l (1 + a_l + b_l)."""
    assert len(a) == len(b), "eq_ip: points of equal length"
    acc = 1
    for x, y in zip(a, b):
        acc = f128.mul(acc, 1 ^ x ^ y)
    return acc


def lift_factor(extra):
    """prod (1 + x) over the extra (high) coordinates of a lifted point
    -- the low-corner factor of morps_core::claim::Placement::mle."""
    acc = 1
    for x in extra:
        acc = f128.mul(acc, 1 ^ x)
    return acc


class Leaf:
    id = ""
    param = []

    def eval(self, inputs):
        raise NotImplementedError


class EqTable(Leaf):
    id = "core.eq_table"

    def eval(self, inputs):
        return eq_table(inputs)


class EqMatrix:
    """The identity matrix's closed form: M(x, y) = eq(x, y)."""

    def mle(self, rows, cols):
        assert len(rows) == len(cols), "the identity is square"
        return eq_ip(rows, cols)


class LiftedClosed:
    """A closed form subcube-lifted to larger dims (the low-corner
    lift, docs/matrix-folding.md section 6):
    M_lift(x, y) = prod_extra(1 + x_l) * prod_extra(1 + y_l) *
    M(x_rest, y_rest), the extra coordinates the high ones beyond
    `inner_dims` -- the matrix morps_pcs::testing::identity_artifact
    emits."""

    def __init__(self, inner, inner_dims):
        self.inner = inner
        self.inner_dims = tuple(inner_dims)

    def mle(self, rows, cols):
        nr, nc = self.inner_dims
        a = lift_factor(rows[nr:])
        b = lift_factor(cols[nc:])
        return f128.mul(f128.mul(a, b), self.inner.mle(rows[:nr], cols[:nc]))


class LiftedIdentityMle(Leaf):
    """`level.matrix_mle` on the lifted identity: M(rows, cols) of the
    `inner`-square identity lifted to (nu_rows, nu_cols), in closed form
    (`LiftedClosed` over `EqMatrix`). The matrix is the leaf's context --
    keyed by the matrix reference the call carries (spec section 5/6),
    supplied here, as morps_sumcheck::accumulate::MatrixMleLeaf holds its matrix.
    param = [nu_rows, nu_cols], the matrix's dims; inputs rows (nu_rows)
    ‖ cols (nu_cols), split at param[0]; one output. A claim row's
    published value, which the lincheck neither sends nor absorbs
    (docs/transcript.md rule 3)."""
    id = "level.matrix_mle"

    def __init__(self, inner, nu_rows, nu_cols):
        self.form = LiftedClosed(EqMatrix(), inner)
        self.nu_rows = nu_rows
        self.nu_cols = nu_cols
        self.param = [nu_rows, nu_cols]

    def eval(self, inputs):
        assert len(inputs) == self.nu_rows + self.nu_cols, "level.matrix_mle: nu_rows + nu_cols inputs"
        rows, cols = inputs[: self.nu_rows], inputs[self.nu_rows :]
        return [self.form.mle(rows, cols)]


# ------------------------------------------------------------ pcs.*

_TRACE_MASK = None


def trace_mask():
    """Bitmask `m` with bit u set iff Tr(x^u) = 1, so that
    Tr(z) = parity(popcount(z & m)).

    Built the slow way once, by the definition
    Tr(z) = sum_{i<128} z^(2^i), which is what makes this an independent
    implementation rather than a transcription of the Rust constant."""
    global _TRACE_MASK
    if _TRACE_MASK is None:
        m = 0
        for u in range(128):
            acc = s = 1 << u
            for _ in range(127):
                s = f128.mul(s, s)
                acc ^= s
            assert acc in (0, 1), "trace not in F2"
            if acc:
                m |= 1 << u
        _TRACE_MASK = m
    return _TRACE_MASK


def trace(z):
    """The absolute trace GF(2^128) -> GF(2), as 0 or 1."""
    return bin(z & trace_mask()).count("1") & 1


class RowMle(Leaf):
    """`pcs.row_mle`: the opening's row u-bar laid on the column cube,
    evaluated at the column point xi -- the row half's terminal factor
    u~(xi) = sum_c eq(xi, c) * row[c]. `param = [nu_c, (col, elem, len)...]`,
    the lane map (docs/verifier-artifact-format.md section 7.1), which
    admission checked (artifact.row_pieces, L11); no matrix context.

    The row is per-proof context: u-bar's elements elem.. sit at cube
    columns col.., every other column zero. A recursive verifier never
    evaluates this leaf -- it is a claim on the child's row -- but a native
    one does, from the proof's u-bar."""

    id = "pcs.row_mle"

    def __init__(self, param, u_bar):
        self.param = list(param)
        self.row = [0] * (1 << param[0])
        for i in range(1, len(param), 3):
            col, elem, n = param[i : i + 3]
            self.row[col : col + n] = u_bar[elem : elem + n]

    def eval(self, inputs):
        assert len(inputs) == self.param[0], "pcs.row_mle: xi is the nu_c column coordinates"
        acc = 0
        for e, u in zip(eq_table(inputs), self.row):
            acc ^= f128.mul(e, u)
        return [acc]


def lincheck_leaves(nu_rows, nu_cols, inner, n_claims):
    """The call-order leaf list of a standalone level lincheck with one
    deferred matrix -- the identity at `inner` dims lifted to
    (nu_rows, nu_cols) -- and `n_claims` claim rows on it."""
    return [LiftedIdentityMle(inner, nu_rows, nu_cols) for _ in range(n_claims)]


def leaves_for(spec):
    """The leaf list an artifact's `"leaves"` fixture entry names."""
    kind = spec["kind"]
    if kind == "linrows":
        return lincheck_leaves(spec["nu_rows"], spec["nu_cols"], spec["inner"], spec["n_claims"])
    raise ValueError(f"unknown leaf set {kind!r}")


# ------------------------------------------------- the level's other leaves


class ShapeError(Exception):
    """A call that cannot be answered as the artifact declares it:
    morps_decider::Error::Shape, or Setup. Never the proof's fault."""


class VectorMle(Leaf):
    """`level.coeff_mle`, `level.sent_mle` (docs/zk-pads.md section 11.1):
    the extension of the call's leading `n` arguments, zero-extended to
    2^l, at its trailing `l` arguments. `param = [l, n]`. The vector is
    the tape's own nodes."""

    def __init__(self, cid, l, n):
        self.id, self.l, self.n = cid, l, n
        self.param = [l, n]

    def eval(self, inputs):
        v, point = inputs[: self.n], inputs[self.n :]
        return [_dot_eq(eq_table(point), v)]


def _dot_eq(eq, v):
    acc = 0
    for e, x in zip(eq, v):
        if x:
            acc ^= f128.mul(e, x)
    return acc


def vector_mle(cid, param, n_inputs):
    """A level's vector MLE from its params, which must fit its arguments
    (morps_artifact::calls::calls)."""
    if len(param) != 2:
        raise ShapeError(f"{cid}: param [l, n]")
    l, n = param
    if n + l != n_inputs or l != _log2_ceil(n):
        raise ShapeError(f"{cid}: {n_inputs} arguments for a vector of {n} in a box of 2^{l}")
    return VectorMle(cid, l, n)


def _log2_ceil(n):
    return max(0, (n - 1).bit_length())


class MatrixMle(Leaf):
    """`level.matrix_mle`: M~(x, y) of the matrix the call names, x its
    first param[0] inputs, placed as its param declares
    (morps_core::claim::Placement; docs/verifier-artifact-format.md section
    7.1)."""

    id = "level.matrix_mle"

    def __init__(self, matrix, param, n_inputs):
        self.matrix, self.param = matrix, list(param)
        if len(param) == 2:
            rows, cols, inner, offset = param[0], param[1], None, 0
        elif len(param) == 5:
            rows, cols, ir, ic, offset = param
            inner = (ir, ic)
        else:
            raise ShapeError(f"an Mle-shaped leaf's param has {len(param)} entries")
        file = matrix.cubes()
        if inner is None:
            if file != (rows, cols):
                raise ShapeError(f"the point is at {rows} x {cols} variables, the matrix at {file[0]} x {file[1]}, no placement is declared")
        else:
            if inner != file:
                raise ShapeError(f"the declared placement lifts a {inner[0]} x {inner[1]} matrix, the file's is {file[0]} x {file[1]}")
            block = 1 << min(inner[1], 127)
            if inner == (rows, cols) or inner[0] > rows or inner[1] > cols or cols >= 127:
                raise ShapeError(f"a {inner[0]} x {inner[1]} matrix does not lift to {rows} x {cols}")
            if offset % block != 0 or offset + block > 1 << cols:
                raise ShapeError(f"a column block at {offset} is not an aligned block of the {cols}-variable cube")
        if n_inputs != rows + cols:
            raise ShapeError(f"{n_inputs} inputs for {rows} x {cols} variables")
        self.rows, self.cols, self.inner, self.offset = rows, cols, inner, offset

    def eval(self, inputs):
        x, y = inputs[: self.rows], inputs[self.rows :]
        if self.inner is None:
            return [self.matrix.mle_at(x, y)]
        ir, ic = self.inner
        v = self.matrix.mle_at(x[:ir], y[:ic])
        return [f128.mul(f128.mul(v, cart.eq_at(x[ir:], 0)), cart.eq_at(y[ic:], self.offset >> ic))]


class LinearMap(Leaf):
    """`core.linear_map`: the matrix the call names applied to the inputs,
    `param = [n_in, n_out]` its columns and rows."""

    id = "core.linear_map"

    def __init__(self, matrix, param):
        if len(param) != 2:
            raise ShapeError(f"a Linear-shaped leaf needs param [n_in, n_out], this one has {len(param)} entries")
        if param[0] != matrix.num_cols or param[1] != matrix.num_rows:
            raise ShapeError(f"the call wants a {param[1]} x {param[0]} matrix, its matrix is {matrix.num_rows} x {matrix.num_cols}")
        self.matrix, self.param = matrix, list(param)

    def eval(self, inputs):
        return self.matrix.apply(list(inputs))


class DualsLinearMap(Leaf):
    """`core.linear_map` on `pcs.untwisted_duals` when the call names no
    file: the setup constant generated from the field (a file-reading
    interpreter may answer it from either)."""

    id = "core.linear_map"

    param = [128, 128]

    def eval(self, inputs):
        return [cart.dot(row, inputs) for row in cart.untwisted_duals()]


def _local_bits(m):
    return sum(f[0] for f in m.fields)


class FixedContract(Leaf):
    """`keccak.fixed_contract`: a one-column vector contracted against a
    fixed-bytes weight: sum over the pieces' cells and the instance box of
    eq(rho_low, l) eq(rho_high, h_l) f[(h << b) | c]
    (morps_decider::Contraction). Param: `[cut_lg, n_pieces]`, then each
    piece and the box, each `[bits, offset, n_fields]` and `[lo, extent,
    lg, stride]` per field (morps_cart::affine::AffineMap::read_param), a
    box that AffineMap::new refuses is refused."""

    id = "keccak.fixed_contract"

    def __init__(self, matrix, param, n_inputs):
        self.matrix, self.param = matrix, list(param)
        at = [0]

        def nxt(what):
            if at[0] >= len(param):
                raise ShapeError(f"keccak.fixed_contract param: ends before {what}")
            v = param[at[0]]
            at[0] += 1
            return v

        def box():
            bits, offset, n = nxt("bits"), nxt("offset"), nxt("a field count")
            fields = [(nxt("lo"), nxt("extent"), nxt("lg"), nxt("stride")) for _ in range(n)]
            m = cart.AffineMap(bits, offset, [(lg, lo, extent, stride) for lo, extent, lg, stride in fields])
            if not cart._affine_map_ok(m):
                raise ShapeError("keccak.fixed_contract param: a box is not an injective affine map")
            return m

        self.cut_lg = nxt("the cut width")
        n_pieces = nxt("the piece count")
        self.pieces = [box() for _ in range(n_pieces)]
        self.high = box()
        if at[0] != len(param):
            raise ShapeError("keccak.fixed_contract param: trailing entries")
        if not self.pieces:
            raise ShapeError("keccak.fixed_contract param: no piece")
        low_bits = self.pieces[0].bits
        if any(p.bits != low_bits or _local_bits(p) != self.cut_lg for p in self.pieces):
            raise ShapeError("keccak.fixed_contract param: the pieces disagree on the cut axis")
        if n_inputs != self.cut_lg + _local_bits(self.high):
            raise ShapeError(f"keccak.fixed_contract: {n_inputs} inputs for {self.cut_lg} + {_local_bits(self.high)} coordinates")
        if matrix.num_cols != 1:
            raise ShapeError(f"a contracted vector has one column, this one {matrix.num_cols}")
        if matrix.num_rows != 1 << (self.high.bits + low_bits):
            raise ShapeError(f"the call contracts over 2^{self.high.bits + low_bits} entries, the vector has {matrix.num_rows}")

    def eval(self, inputs):
        low, high = inputs[: self.cut_lg], inputs[self.cut_lg :]
        eq_low, eq_high = eq_table(low), eq_table(high)
        shift = self.pieces[0].bits
        cells = [c for p in self.pieces for c in cart._cells(p)]
        high_cells = cart._cells(self.high)
        column = self.matrix.sparse_column()
        out = 0
        for hl, hf in high_cells:
            inner = 0
            base = hf << shift
            for ll, lf in cells:
                v = column.get(base | lf, 0)
                if v:
                    inner ^= f128.mul(eq_low[ll], v)
            if inner:
                out ^= f128.mul(eq_high[hl], inner)
        return [out]


def matrix_leaf(cid, matrix, param, n_inputs, n_outputs):
    """The leaf for a call that names a matrix, by its id."""
    if cid == "level.matrix_mle":
        return MatrixMle(matrix, param, n_inputs)
    if cid == "core.linear_map":
        return LinearMap(matrix, param)
    if cid == "keccak.fixed_contract":
        return FixedContract(matrix, param, n_inputs)
    raise ShapeError(f"a call names matrix context under id {cid!r}, which has no shape")
