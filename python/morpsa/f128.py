"""GF(2^128) in the 0x87 polynomial basis.

The only arithmetic semantics in the artifact format
(docs/verifier-artifact-format.md section 1): bit i of a 128-bit value is
the coefficient of x^i, addition is XOR, multiplication is carry-less
multiplication reduced by x^128 + x^7 + x^2 + x + 1 (the 0x87 fold).
Serialization: two little-endian u64s, low word first, so the 16-byte
encoding is simply the little-endian u128.
"""

MASK = (1 << 128) - 1


def add(a: int, b: int) -> int:
    return a ^ b


def _clmul(a: int, b: int) -> int:
    """Carry-less product via 4-bit windows of b."""
    # Table of a * n for nibble n: powers of two are shifts, the rest
    # split off their lowest set bit.
    t = [0] * 16
    for i in (1, 2, 4, 8):
        t[i] = a << (i.bit_length() - 1)
    for n in range(3, 16):
        if t[n] == 0:
            t[n] = t[n & (n - 1)] ^ t[n & -n]
    r = 0
    shift = 0
    while b:
        r ^= t[b & 0xF] << shift
        b >>= 4
        shift += 4
    return r


def _reduce(r: int) -> int:
    # Fold the high half down with x^128 = x^7 + x^2 + x + 1; the fold's
    # own overflow (up to 7 bits) folds again, terminating.
    while r >> 128:
        h = r >> 128
        r ^= (h << 128) ^ h ^ (h << 1) ^ (h << 2) ^ (h << 7)
    return r


def mul(a: int, b: int) -> int:
    return _reduce(_clmul(a, b))


def multiplier(a: int):
    """b -> a*b, for a run of products by one element: an 8-bit window
    table of `a`, built once. The result is mul's, and `use_galois` is
    honoured."""
    if mul is not _DEFAULT_MUL:
        return lambda b: mul(a, b)
    t = [0] * 256
    t[1] = a
    for i in range(2, 256):
        t[i] = (t[i >> 1] << 1) ^ (a if i & 1 else 0)

    def by(b: int) -> int:
        r = shift = 0
        while b:
            r ^= t[b & 0xFF] << shift
            b >>= 8
            shift += 8
        return _reduce(r)

    return by


_DEFAULT_MUL = mul


def from_bytes(b: bytes) -> int:
    assert len(b) == 16
    return int.from_bytes(b, "little")


def to_bytes(v: int) -> bytes:
    return v.to_bytes(16, "little")


def use_galois() -> str:
    """Route multiplication through the external `galois` package
    (https://pypi.org/project/galois/), so the verifier's math — like
    its hashing via hashlib — comes entirely from outside this
    repository. galois's integer convention (bit i = coefficient of
    x^i) is ours, so only the modulus needs stating. Slower per
    operation; semantics identical (the fixture KATs check it).
    Returns a description of the backend for display."""
    import galois

    gf = galois.GF(2**128, irreducible_poly="x^128 + x^7 + x^2 + x + 1", verify=False)

    def mul_galois(a: int, b: int) -> int:
        return int(gf(a) * gf(b))

    global mul
    mul = mul_galois
    return f"galois {galois.__version__}"
