"""Known-answer tests for the primitives, runnable without fixtures:

    python3 -m morpsa.test_kats        (from python/)

The anchors are Rust's: the byte-level transcript and grind KATs
pinned in morps-core/src/transcript.rs and the fresh-sponge digests of
morps_hash's hashers, recomputed here with hashlib alone.
"""

import hashlib

from .sponge import (
    RATE,
    Transcript,
    framed,
    fresh_hash,
    hash_permutations,
    salted_permutations,
)


def test_transcript_kats():
    # kat_bytes_are_stable (morps-core/src/transcript.rs).
    t = Transcript(b"morps-kat")
    t.absorb_scalar(0x0123_4567_89AB_CDEF)
    t.absorb_slice([1, 2, 3])
    t.absorb_bytes(b"payload")
    assert t.challenge() == 0xB39A25B9C6190F818933C4988AB44423
    assert t.challenge() == 0x5D15EB0563714BDD01419D2C994262DA
    # kat_eight_items_close_in_their_block: six items a step, the sixth
    # at slot 7 with its tag in lane 16's high bits, then a second step
    # chained on the first's digest (docs/hash-function.md sections 3-4).
    t = Transcript(b"morps-kat")
    for i in range(1, 9):
        t.absorb_tagged(0x0E, [i])
    assert t.challenge() == 0x6BF69C39F0E6D1307BC92F368DFAAFE1
    # kat_keyed_opening: the label, a key and a state in one block
    # (docs/hash-function.md section 4, the transcript's opening).
    t = Transcript.keyed(b"morps-kat", bytes(range(64)))
    t.absorb_tagged(0x0E, [7])
    assert t.challenge() == 0x1954D783B85D2EC34E0181B7CD1F93A4
    assert t.challenge() == 0x011E22D2124F8244299BAD8D6601C922
    # kat_keyed_opening_with_a_parameter: a key, one parameter and a state
    # (docs/network-parameters.md section 2.2): byte 133 is 0x50 and the
    # transcript reads the three parts back.
    item = bytes(range(80))
    t = Transcript.keyed(b"morps-kat", item)
    assert t.sponge.blocks[0][128 + 5] == 0x50 and (t.key(), t.params(), t.state()) == (item[:32], item[32:48], item[48:])
    t.absorb_tagged(0x0E, [7])
    assert t.challenge() == 0x33F5A88615C94FA3063557B89735CAB2
    assert t.challenge() == 0x457C8BBC2B4797FD44B027831A8B4C1E


def test_grind_kat():
    """The grind on the transcript (docs/hash-function.md section 5.1)
    against the Rust anchor (morps-core/src/transcript.rs,
    `grind_kat_is_stable`): a full eight-element message, then the
    nonce ground at ten bits, which is the smallest whose absorbed
    message makes the next challenge's lane 1 end in ten zero bits --
    and the bit test that judges it."""
    from .sponge import grind_ok

    t = Transcript(b"morps-kat")
    t.absorb_tagged(0x31, list(range(1, 9)))
    n = t.grind(0x32, 10)
    t.absorb_tagged(0x32, [n])
    c = t.challenge()
    assert (n, c) == (1532, 0x05ED4885E91068000A8C3473FDE0FC56), (n, hex(c))
    # Its lane 1 ends in eleven zero bits, one past the ten ground.
    assert grind_ok(c, 11) and not grind_ok(c, 12) and grind_ok(c ^ (1 << 64), 0)


def test_fresh_sponge_hash_format():
    """**The cross-language pin on the fresh-sponge message format**
    (docs/hash-function.md section 4.1): the payload at 128 bytes to a
    136-byte rate block from byte 0 of block 0, with lane 16 a side
    channel addressed by block -- the domain tag on block 0, a salt's
    halves on blocks B-3 and B-2, the padding on the closing block --
    hashed with stock SHA3-256.

    The digests below come from morps_hash's own hashers, so this is
    the format and not a restatement of `fresh_hash`: if anything moved
    on the Rust side -- where the tag sits, which lane is free of
    payload, where the salt rides -- these stop matching. The lengths
    span every boundary the format has: 128 payload bytes is the first
    message that exactly fills a block, and it must not cost a second.
    """
    node = fresh_hash(0x11, bytes([1] * 32) + bytes([2] * 32))
    assert node.hex() == (
        "ae8959ed197524209a909e160bf3f4515594f7e79c1cda0dd291011cf3a4cb0f"
    ), node.hex()
    leaves_want = {
        0: "6b645c8b42b091acae6b6125d47a0eb1b072cdbe6f87e9745421a16badb1b77a",
        128: "108c32cc5c59c665797fddbad1755773de04a0b61335dae69c37d66c09dbdbd0",
        129: "67d0a19e5b491aa22e2b08761c64d52efe3a1caad5b6681be88ec88bb6093395",
        300: "7b6a0cef75b5a155b0ac88b74e2b722e2d8e3e11e376dd46eeb905d15a2fe3b7",
    }
    for n, want in leaves_want.items():
        body = bytes((i * 13 + 1) & 0xFF for i in range(n))
        assert fresh_hash(0x10, body).hex() == want, n
    cap = b"".join(bytes([i] * 32) for i in range(5))
    assert fresh_hash(0x12, cap).hex() == (
        "76d6e22e3d8b3e464205db4f3255fe844c3849b986f8e4b4a3ead2cbb362ed7a"
    )

    # The HIDING leaf: 16 bytes of salt in the side channel, which move
    # the digest without moving a payload byte or buying a block.
    salt = bytes(((i * 3 + 1) & 0xFF) for i in range(16))
    body = bytes((i * 13 + 1) & 0xFF for i in range(1000))
    assert fresh_hash(0x10, body, salt).hex() == (
        "3698bfc4b5ad37c68f4f1c13c816f0a8dd90a2ecc11650088b39dea049396834"
    )
    assert fresh_hash(0x10, body, salt) != fresh_hash(0x10, body)
    assert len(framed(0x10, body, salt)) == len(framed(0x10, body))

    # The layout itself, on the absorbed string: the tag at byte 128 of
    # block 0, the salt in the lanes of blocks B-3 and B-2, every other
    # interior lane zero.
    s = framed(0x10, body, salt)
    blocks = hash_permutations(len(body))
    assert blocks == 8

    def lane(b):
        return s[b * RATE + 128 : (b + 1) * RATE]

    assert s[128] == 0x10 and lane(0)[1:] == bytes(7)
    assert lane(blocks - 3) == salt[:8]
    assert lane(blocks - 2) == salt[8:]
    assert all(lane(b) == bytes(8) for b in range(1, blocks - 3))

    # The block count, and the one edge it exists to state: neither the
    # tag nor the padding nor the salt is payload, so none buys a block.
    assert [hash_permutations(n) for n in (0, 127, 128, 129, 256, 257)] == [1, 1, 1, 2, 2, 3]

    # The one exception, and where it stops: a salted message needs two
    # free side lanes, so below 385 payload bytes it is zero-extended to
    # four blocks. At and above it the two counts agree.
    assert [salted_permutations(n) for n in (0, 128, 384, 385, 512, 513)] == [4, 4, 4, 4, 4, 5]
    assert all(salted_permutations(n) == hash_permutations(n) for n in (385, 512, 1000, 4096))
    short = framed(0x10, b"abc", salt)
    assert len(short) == 3 * RATE, len(short)
    assert short[128] == 0x10 and short[RATE + 128 : RATE + 136] == salt[:8]
    assert short[2 * RATE + 128 : 2 * RATE + 136] == salt[8:]

    # And the raw entry is untouched by any of it.
    assert hashlib.sha3_256(b"morps").digest() != fresh_hash(0x10, b"morps")


def _points(seed, n):
    s = seed | 1
    out = []
    for _ in range(n):
        v = 0
        for _ in range(2):
            s ^= (s << 13) & 0xFFFFFFFFFFFFFFFF
            s ^= s >> 7
            s ^= (s << 17) & 0xFFFFFFFFFFFFFFFF
            v = (v << 64) | s
        out.append(v)
    return out


def test_leaf_identities():
    """The closed forms against their tables: eq_ip is the pairing of two
    eq tables; the lifted identity's closed form is the dense lifted
    identity's MLE."""
    from . import f128, leaves

    a, b = _points(0xA, 4), _points(0xB, 4)
    ta, tb = leaves.eq_table(a), leaves.eq_table(b)
    pair = 0
    for x, y in zip(ta, tb):
        pair ^= f128.mul(x, y)
    assert leaves.eq_ip(a, b) == pair

    nr, nu = 2, 4
    gamma, r = _points(0xC, nr), _points(0xD, nu)
    form = leaves.LiftedClosed(leaves.EqMatrix(), (nr, nr))
    eg, er = leaves.eq_table(gamma), leaves.eq_table(r)
    dense = 0  # M[i][j] = 1 iff i == j < 2^nr, over the lifted 2^nr x 2^nu
    for i in range(1 << nr):
        dense ^= f128.mul(eg[i], er[i])
    assert form.mle(gamma, r) == dense
    assert leaves.LiftedIdentityMle((nr, nr), nr, nu).eval(gamma + r) == [dense]


def test_row_mle_kat():
    """`pcs.row_mle` against the Rust anchor
    (morps-pcs/src/ligero/protocol/tests.rs, `row_mle_kat`), on the same
    formula-generated row and point; then its identities: a Boolean point
    reads one entry of the row, LSB-first, and the leaf is linear in the
    row. No fixture carries a level's tape yet, so this is the
    cross-language pin."""
    from . import leaves

    row = [
        ((0x9E37_79B9_7F4A_7C15 * (c + 1)) % (1 << 64))
        | (((0xBF58_476D_1CE4_E5B9 * (c + 1)) % (1 << 64)) << 64)
        for c in range(8)
    ]
    xi = [
        ((0xD1B5_4A32_D192_ED03 * (k + 1)) % (1 << 64))
        | (((0x94D0_49BB_1331_11EB * (k + 1)) % (1 << 64)) << 64)
        for k in range(3)
    ]
    leaf = leaves.RowMle([3, 0, 0, 8], row)
    assert leaf.param == [3, 0, 0, 8]
    got = leaf.eval(xi)
    assert got == [0xFE6E_28E3_86A6_95BD_06C0_55B6_7CA0_F663], hex(got[0])

    for c in range(8):
        assert leaf.eval([(c >> k) & 1 for k in range(3)]) == [row[c]], f"column {c}"
    other = _points(0x5E, 8)
    both = leaves.RowMle([3, 0, 0, 8], [a ^ b for a, b in zip(row, other)]).eval(xi)[0]
    assert both == got[0] ^ leaves.RowMle([3, 0, 0, 8], other).eval(xi)[0]
    # A lane map of two pieces: columns 0..2 and 5..7 hold elements 1..3
    # and 3..5, the rest zero.
    laid = leaves.RowMle([3, 0, 1, 2, 5, 3, 2], row).row
    assert laid == [row[1], row[2], 0, 0, 0, row[3], row[4], 0], laid


def test_proof_file_codec():
    """The MORPSP01 codec on a toy shape, no fixture needed
    (docs/proof-format.md sections 3-4; morps_artifact::file's own unit
    tests): a tape of sixteen cap entries, sixteen ring-switch chunks (so
    width 128) and one round, the query half's nonce after it; a record
    of four rows, two of them P-rows, at log_domain 6 and three queries,
    which puts the cap at depth 4 and a path at two siblings. Both ways
    round at section 3.1's size, and every rule of section 4 by its own
    error. The deployed files run the same table in test_decider."""
    from . import artifact, proof, sponge

    events = (
        [("read_clear", 0x33, 2)] * 16 + [("squeeze",), ("read_clear", 0x35, 7)] + [("read_clear", 0x30, 8)] * 15
        + [("squeeze",), ("read", 0x0C, 2), ("squeeze",), ("read_clear", 0x32, 1)] + [("squeeze",)] * 3
    )
    op = artifact.Opening(n_rows=4, log_domain=6, n_queries=3, grind_bits=0, fold_grind_bits=0)
    def toy(mode):
        return artifact.LevelArtifact(
            artifact.Artifact(mode, (16 * 2 + 127 + 2 + 1, 6, 0, 0), events, [], [], [], [], [], [], [], [], bytes([7] * 32)),
            artifact.Level(opening=op),
        )

    art = toy(artifact.PADS)
    sched = proof.schedule(art)
    assert sched == [(0x33, 2)] * 16 + [(0x35, 7)] + [(0x30, 8)] * 15 + [(0x0C, 2), (0x32, 1)]
    reads = [(t, [(k * 0x9E37_79B9_7F4A_7C15 + j) % (1 << 128) for j in range(a)]) for k, (t, a) in enumerate(sched)]
    reads[-1] = (0x32, [1372])
    columns = [(bytes([1] * 16), bytes(range(64))), (bytes([2] * 16), bytes(range(64, 128)))]
    siblings = [bytes([k] * 32) for k in range(4)]
    pf = proof.ProofFile(proof.Header(art.hash, bytes([9] * 64), b"toy"), reads, columns, siblings)
    data = proof.encode(pf, art)
    head = 8 + 32 + 4 + 64 + 4 + 3
    count = head + 16 * (32 + 127 + 2 + 1)
    assert len(data) == count + 4 + 2 * (16 + 64) + 4 * 32
    back = proof.decode(data, art)
    assert (back.header, back.reads, back.columns, back.siblings) == (pf.header, reads, columns, siblings)
    assert back.nonce == 1372
    assert back.cap()[0] == reads[0][1][0].to_bytes(16, "little") + reads[0][1][1].to_bytes(16, "little")
    assert proof.encode(back, art) == data

    def refused(b, err):
        try:
            proof.decode(bytes(b), art)
        except err:
            return True
        return False

    for cut in range(len(data)):
        want = proof.BadMagic if cut < 8 else proof.Truncated if cut < count + 4 else proof.BadTail
        assert refused(data[:cut], want), cut
    assert refused(data + b"\x00", proof.Truncated)
    # The deferred outputs (section 3.8): a count, then that many elements,
    # after the siblings; a file without them is the same file cut there.
    wd = proof.encode(proof.ProofFile(pf.header, reads, columns, siblings, [5, 1 << 127]), art)
    assert len(wd) == len(data) + 4 + 2 * 16 and wd[: len(data)] == data
    back = proof.decode(wd, art)
    assert back.deferred == [5, 1 << 127] and back.siblings == siblings and proof.encode(back, art) == wd
    for cut in range(len(data) + 1, len(wd)):
        assert refused(wd[:cut], proof.Truncated if cut < len(data) + 4 else proof.BadDeferred), cut
    assert refused(wd + b"\x00", proof.BadDeferred)
    assert refused(data + (0).to_bytes(4, "little"), proof.BadDeferred)
    for at, err in [(8, proof.WrongArtifact), (count - 8, proof.BadNonce), (count - 1, proof.BadNonce)]:
        b = bytearray(data)
        b[at] ^= 1
        assert refused(b, err), at
    for n, err in [(0, proof.BadCount), (3, proof.BadTail), (4, proof.BadCount)]:
        b = bytearray(data)
        b[count : count + 4] = n.to_bytes(4, "little")
        assert refused(b, err), n
    b = bytearray(data)
    b[40:44] = (33).to_bytes(4, "little")
    assert refused(b, proof.BadPublic)

    # The encoder refuses what has no byte form.
    def unencodable(err, **kw):
        parts = {"header": pf.header, "reads": reads, "columns": columns, "siblings": siblings, **kw}
        try:
            proof.encode(proof.ProofFile(**parts), art)
        except err:
            return True
        return False

    assert unencodable(proof.BadNonce, reads=reads[:-1] + [(0x32, [1 << 64])])
    assert unencodable(proof.BadShape, reads=reads[:-2] + [(0x0C, [1]), reads[-1]])
    assert unencodable(proof.BadShape, reads=reads[1:] + reads[:1])
    assert unencodable(proof.BadCount, columns=[], siblings=[])
    assert unencodable(proof.BadShape, siblings=siblings[1:])
    assert unencodable(proof.BadShape, columns=[columns[0], (columns[1][0], columns[1][1][1:])])
    assert unencodable(proof.BadPublic, header=pf.header._replace(public=bytes(33)))
    assert unencodable(proof.WrongArtifact, header=pf.header._replace(artifact=bytes(32)))

    # The same toy at the clear mode (MORPSC20): a column carries no salt,
    # so each is 16 bytes shorter, and one mode's file is refused by the
    # other's shape by its length (morps_artifact::file's
    # `a_plain_file_carries_no_salt`).
    clear = toy(artifact.PADS_CLEAR)
    bare = [(b"", p) for _, p in columns]
    cf = proof.ProofFile(pf.header, reads, bare, siblings)
    cdata = proof.encode(cf, clear)
    assert len(cdata) == len(data) - 2 * 16 and cdata[: count + 4] == data[: count + 4]
    back = proof.decode(cdata, clear)
    assert back.columns == bare and proof.encode(back, clear) == cdata
    assert proof.FileShape(clear).column_bytes() == 64
    for b, a, err in [(data, clear, proof.BadDeferred), (cdata, art, proof.BadTail)]:
        try:
            proof.decode(b, a)
        except err:
            pass
        else:
            raise AssertionError(f"a {a.mode} shape read the other mode's file")
    try:
        proof.encode(pf, clear)
    except proof.BadShape:
        pass
    else:
        raise AssertionError("a salted column encoded under the clear mode")
    # The clear leaf is the unsalted message, not a zero salt.
    assert sponge.fresh_hash(sponge.MERKLE_LEAF, bytes(64)) != sponge.fresh_hash(sponge.MERKLE_LEAF, bytes(64), bytes(16))

    # The record is the artifact's: a tape with no level part has no
    # proof file. (Section 3.4's two checks of the record against the tape
    # are the artifact loader's, rules L1 and L3: test_decider's level
    # cases.)
    tape_only = artifact.Artifact(artifact.PADS, (16 * 2 + 127 + 2 + 1, 6, 0, 0), events, [], [], [], [], [], [], [], [], bytes([7] * 32))
    try:
        proof.FileShape(tape_only)
    except proof.BadShape:
        pass
    else:
        raise AssertionError("a tape-only artifact has a file shape")


def test_modes():
    """The magics' modes (section 2): the magic names the mode, and any
    other magic is refused."""
    from . import artifact

    assert artifact.MODES == {b"MORPSA20": artifact.PADS, b"MORPSC20": artifact.PADS_CLEAR}
    assert (artifact.PADS.salt_bytes, artifact.PADS_CLEAR.salt_bytes) == (16, 0)
    for magic in (b"MORPSX09", b"MORPSA08", b"MORPSC11", b"MORPSA10"):
        try:
            artifact.decode(magic + bytes(56))
        except artifact.ArtifactError as e:
            assert e.rule is None and "magic" in str(e)
        else:
            raise AssertionError(magic)



def test_inputs_are_the_public_item():
    """A deciding run's inputs are the public item its transcript's keyed
    constructor absorbed -- the key's two elements, then the state's, cut to
    the tape's input count -- and nothing else (interp.public_inputs,
    morps_core::interp::public_inputs): a wrong value, a wrong count, a
    transcript keyed otherwise or not at all, and a tape reading more than
    the public item's four elements are each refused."""
    from . import artifact, interp

    key, state = bytes(range(1, 33)), bytes(range(33, 65))
    public = key + state
    k0, k1 = int.from_bytes(key[:16], "little"), int.from_bytes(key[16:], "little")
    s0, s1 = int.from_bytes(state[:16], "little"), int.from_bytes(state[16:], "little")

    def tape(n):
        nodes = [("input", i) for i in range(n)]
        return artifact.Artifact(artifact.PADS, (0, 0, n, 0), [], nodes, [], [], [], list(range(n)), [], [], [], bytes(32))

    def refused(art, inputs, t):
        try:
            interp.run(art, [], inputs, t, interp.ListReplay([]))
        except interp.Reject:
            return True
        return False

    t = Transcript.keyed(b"inputs", public)
    assert interp.public_inputs(tape(4), t) == [k0, k1, s0, s1]
    assert interp.run(tape(4), [], [k0, k1, s0, s1], t, interp.ListReplay([])) == [k0, k1, s0, s1]
    assert interp.run(tape(2), [], [k0, k1], t, interp.ListReplay([])) == [k0, k1], "cut to the tape's count"
    assert interp.run(tape(0), [], [], t, interp.ListReplay([])) == []
    assert refused(tape(4), [k0, k1, s0 ^ 1, s1], t), "a wrong state"
    assert refused(tape(4), [k1, k0, s0, s1], t), "the key's elements swapped"
    assert refused(tape(3), [k0, k1, s0, s1], t), "one input too many"
    assert refused(tape(4), [k0, k1, s0], t), "one input too few"
    assert refused(tape(1), [k0], Transcript.keyed(b"inputs", bytes(32))), "another key"
    # A key alone: the state reads zero.
    assert interp.public_inputs(tape(4), Transcript.keyed(b"inputs", key)) == [k0, k1, 0, 0]
    # No public item absorbed: every element reads zero, so the key's
    # elements are not the inputs of a transcript that absorbed the key
    # as raw bytes -- only keyed remembers it, as in Rust.
    raw = Transcript(b"inputs")
    raw.absorb_bytes(key)
    assert interp.public_inputs(tape(2), raw) == [0, 0]
    assert refused(tape(2), [k0, k1], raw)
    try:
        interp.public_inputs(tape(5), t)
    except interp.Reject:
        pass
    else:
        raise AssertionError("a tape reading five inputs was given some")
    assert refused(tape(5), [k0, k1, s0, s1, 0], t), "more inputs than the public item"


def test_fold_nonce_reads():
    """A row round's grind (docs/pcs-interface.md section 9): the toy of
    test_proof_file_codec with its round ground -- a FoldNonce (0x34)
    after the RoundPair, then alpha and the grind's challenge. The nonce
    is a read of the schedule, refused with a high half like the query
    nonce (BadNonce), and fold_grinds picks the second squeeze after it."""
    from . import artifact, proof

    events = (
        [("read_clear", 0x33, 2)] * 16 + [("squeeze",), ("read_clear", 0x35, 7)] + [("read_clear", 0x30, 8)] * 15
        + [("squeeze",), ("read_clear", 0x0C, 2), ("read_clear", 0x34, 1), ("squeeze",), ("squeeze",), ("read_clear", 0x32, 1)]
        + [("squeeze",)] * 3
    )
    op = artifact.Opening(n_rows=4, log_domain=6, n_queries=3, grind_bits=0, fold_grind_bits=0)
    art = artifact.LevelArtifact(
        artifact.Artifact(artifact.PADS, (16 * 2 + 127 + 2 + 1 + 1, 7, 0, 0), events, [], [], [], [], [], [], [], [], bytes([7] * 32)),
        artifact.Level(opening=op._replace(fold_grind_bits=1)),
    )
    sched = proof.schedule(art)
    assert sched == [(0x33, 2)] * 16 + [(0x35, 7)] + [(0x30, 8)] * 15 + [(0x0C, 2), (0x34, 1), (0x32, 1)]
    assert proof.fold_grinds(events, [10, 11, 12, 13]) == [13], "the second squeeze after the nonce"
    reads = [(t, [k + j for j in range(a)]) for k, (t, a) in enumerate(sched)]
    columns = [(bytes([1] * 16), bytes(range(64))), (bytes([2] * 16), bytes(range(64, 128)))]
    siblings = [bytes([k] * 32) for k in range(4)]
    pf = proof.ProofFile(proof.Header(art.hash, bytes([9] * 64), b"toy"), reads, columns, siblings)
    data = proof.encode(pf, art)
    assert proof.decode(data, art).reads == reads
    head = 8 + 32 + 4 + 64 + 4 + 3
    fold_at = head + 16 * (32 + 127 + 2)
    b = bytearray(data)
    b[fold_at + 8] ^= 1
    try:
        proof.decode(bytes(b), art)
    except proof.BadNonce:
        pass
    else:
        raise AssertionError("a fold nonce with a high half decoded")
    high = [(t, [v[0] | (1 << 64)] if t == 0x34 else v) for t, v in reads]
    try:
        proof.encode(proof.ProofFile(pf.header, high, columns, siblings), art)
    except proof.BadNonce:
        pass
    else:
        raise AssertionError("a fold nonce with a high half encoded")


# morps_core::interp's tests::the_source_tape_kat: the toy `s + r*x1 + x2`
# (a claimed sum, a challenge, a pair) as a tape-only artifact under
# MORPSA20, an honest proof of it, and its outputs `r*x1`, `x2`.
SOURCE_KAT_ARTIFACT = bytes.fromhex(
    "4d4f525053413230030000000100000000000000000000000200000001000000000000000000000001000000"
    "0100000000000000010000000000000000000000000000000000000001000000020000000000000000000000"
    "0000000003000000000000000000000000000000010000000000000000000000020000000000000000000000"
    "00000000060000000100000000000000000000000000000010000f01020000000010000c0203020000000601"
    "000000020000000f0300040100050000000400000003000000"
)
SOURCE_KAT_PROOF = bytes.fromhex(
    "111100000000000000000000000000002222000000000000000000000000000068f75ddb2b4f6b1883952ee21eabc76d"
)
SOURCE_KAT_OUTPUTS = [0x6DC7AB1EE22E9583186B4F2BDB5DE679, 0x6DC7AB1EE22E9583186B4F2BDB5DF768]

# morps_core::interp's tests::the_padded_row_kat: the same toy with its
# check as a relation in the relations section, a proof padded at the
# committed pads, those pads, and the relation at the run's values.
PADDED_KAT_ARTIFACT = bytes.fromhex(
    "4d4f525053413230030000000100000000000000000000000200000001000000010000000000000001000000"
    "0100000000000000010000000000000000000000000000000000000001000000020000000000000000000000"
    "0000000003000000000000000000000000000000000000000100000003000000020000000000000000000000"
    "00000000090000000100000000000000000000000000000010000f01020000000010000c0203020000000601"
    "000000020000000f030004010000000000000500000003000000000000000600000001000000010000000200"
    "0000060000000400000003000000"
)
PADDED_KAT_PROOF = bytes.fromhex(
    "1111000000000000000000000000000022220000000000000000000000000000e4d192428f3dca1142f40d150d53f0c7"
)
PADDED_KAT_PADS = [0x5151, 0x6262, 0x7373]
PADDED_KAT_ROW = (
    0xAA37F813F72361C109A172A499CF268C,
    [(0, 1), (1, 0xBC7B64A5E9DD89BE6F672008FEC3C9DF), (2, 1)],
)

# morps_core::artifact's tests::one_grammar_round_trips_and_refuses: a
# source tape of one check, Z(0) (a committed cell), under MORPSA20.
Z_CELL_KAT = bytes.fromhex(
    "4d4f525053413230000000000000000000000000010000000000000000000000000000000000000000000000"
    "0000000000000000000000000100000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000010000000000000000000000000000000000000000000000"
    "0000000001000000080000000000000000"
)


def _kat_reads(proof_bytes):
    from . import f128
    elems = [f128.from_bytes(proof_bytes[i:i + 16]) for i in range(0, len(proof_bytes), 16)]
    return [(0x0F, elems[:1]), (0x0C, elems[1:])]


def _u32s(*xs):
    return b"".join(x.to_bytes(4, "little") for x in xs)


def _tape_bytes(events, nodes=(), z_cells=0, inputs=0, calls=None, checks=(), relations=(), outputs=(), matrices=(), magic=b"MORPSA20", sets=()):
    """A tape part from its records: `events` a schedule (its reads and
    squeezes; a "call" item only counts a call), `nodes` as `(kind,
    *fields)` (a constant's field its value, a kind-15 node's its
    `[(x, c)]` terms), then a node for each element and challenge in
    schedule order; the first node naming a read's first element is written
    as its read (kind 16, or 17 for a true value). `calls` each a matrix
    index (None: the sentinel; default, none for every call event) or a call
    `(id, param, n_inputs)` whose inputs are node 0, `relations` as decoded,
    `sets` each a query set's bytes (`_set`). The header's totals are the
    records'; `perms` is written 0, which python/morpsa does not check."""
    from . import artifact

    reads = [e for e in events if e[0] in artifact.READS]
    msgs = sum(e[2] for e in reads)
    challenges = sum(1 for e in events if e == ("squeeze",))
    n_calls = sum(1 for e in events if e == ("call",))
    calls = [None] * n_calls if calls is None else calls
    atoms, t, j = [], 0, 0
    for e in events:
        if e[0] in artifact.READS:
            atoms += [(3, t + i) for i in range(e[2])]
            t += e[2]
        elif e == ("squeeze",):
            atoms.append((2, j))
            j += 1
    allnodes = list(nodes) + atoms
    pool = sorted({n[1] for n in allnodes if n[0] == 0} | {c for n in allnodes if n[0] == 15 for _, c in n[1]})
    kinds = dict.fromkeys(artifact.KINDS, 0)
    body, left, next_t, n_terms, body_nodes = b"", iter(reads), 0, 0, []
    for n in allnodes:
        k = n[0]
        if k in (3, 14) and n[1] == next_t and next_t < msgs:
            rd = next(left)
            k = 16 if n[0] == 3 else 17
            body += bytes([k, {"read": 0, "read_clear": 6}[rd[0]], rd[1], rd[2]])
            next_t += rd[2]
        elif k == 0:
            body += bytes([0]) + _u32s(pool.index(n[1]))
        elif k == 15:
            units = [t for t in n[1] if t[1] == 1]
            weighted = [t for t in n[1] if t[1] != 1]
            i = len(body_nodes)
            body += bytes([15, len(units), len(weighted)]) + bytes(i - 1 - x for x, _ in units)
            body += b"".join(bytes([i - 1 - x, pool.index(c)]) for x, c in weighted)
            n_terms += len(n[1])
        else:
            body += bytes([k]) + _u32s(*n[1:])
        if k in kinds:
            kinds[k] += 1
        body_nodes.append(n)
    calls_b, n_params, n_args, node_args = b"", 0, 0, 0
    for m in calls:
        if isinstance(m, tuple):
            cid, param, n_in = m
            calls_b += _u32s(len(cid)) + cid.encode() + _u32s(len(param)) + b"".join(p.to_bytes(16, "little") for p in param)
            calls_b += _u32s(n_in) + b"".join(bytes([0]) + _u32s(0) for _ in range(n_in)) + _u32s(1, artifact.NO_MATRIX)
            n_params, n_args, node_args = n_params + len(param), n_args + n_in, node_args + n_in
        else:
            calls_b += _u32s(1) + b"x" + _u32s(0, 0, 0, artifact.NO_MATRIX if m is None else m)
    n_row_terms = sum(len(ts) for _, ts in relations)
    roots = len(reads) + challenges + len(relations) + n_row_terms + node_args + len(checks) + len(outputs)
    out = magic + _u32s(msgs, challenges, inputs, z_cells, 0, len(pool), *kinds.values())
    out += _u32s(n_terms, len(calls), n_params, n_args, len(checks), len(relations), n_row_terms, len(outputs), len(matrices), 0, len(sets), roots)
    out += b"".join(matrices) + b"".join(v.to_bytes(16, "little") for v in pool) + body + calls_b
    out += _u32s(*checks)
    for const, terms in relations:
        out += _u32s(const, len(terms)) + b"".join(_u32s(*t) for t in terms)
    out += _u32s(*outputs)
    return out + b"".join(sets)


def _set(root, queries, log_domain=1, grind=0, rows=1, salted=0, point=(), fold_grind=0, message=(0, 1)):
    """A query set's bytes (docs/verifier-artifact-format.md section 2):
    `root`, `queries` and `message` as (start, end), matrix 0."""
    out = _u32s(root[0], root[1] - root[0], queries[0], queries[1] - queries[0]) + bytes([log_domain, grind]) + _u32s(rows)
    out += bytes([salted, len(point)]) + _u32s(*point) + bytes([fold_grind, 0])
    return out + _u32s(0, message[0], message[1] - message[0])


def _refused(decode, data, msg, rule=None):
    """`decode(data)` raises an ArtifactError naming `msg`, by `rule`."""
    from . import artifact

    try:
        decode(data)
    except artifact.ArtifactError as e:
        assert msg in str(e) and e.rule == rule, (msg, rule, e.rule, str(e))
    else:
        raise AssertionError(f"accepted, want {msg!r}")


def test_source_tape_kat():
    """A tape-only artifact (verifier-artifact-format.md sections 3, 4):
    the toy decodes under MORPSA20, runs to the Rust outputs, refuses a
    moved claim, and a read of a kind other than 0 or 6 is refused under both
    magics; the earlier series' magics are refused by name; a committed
    cell (node kind 8) decodes on a source tape and has no value in a
    deciding run; a level's magic on a tape that reads no Cap is L1."""
    from . import artifact, interp

    art, end = artifact.decode_tape(SOURCE_KAT_ARTIFACT)
    assert end == len(SOURCE_KAT_ARTIFACT)
    assert art.mode is artifact.PADS
    assert art.events == [("read", 0x0F, 1), ("squeeze",), ("read", 0x0C, 2)]
    reads = _kat_reads(SOURCE_KAT_PROOF)
    out = interp.run(art, [], [], Transcript(b"kat-toy"), interp.ListReplay(reads))
    assert out == SOURCE_KAT_OUTPUTS, out
    bad = [(0x0F, [reads[0][1][0] ^ 1]), reads[1]]
    try:
        interp.run(art, [], [], Transcript(b"kat-toy"), interp.ListReplay(bad))
        raise AssertionError("a false claim accepted")
    except interp.Reject:
        pass
    assert artifact.decode(SOURCE_KAT_ARTIFACT).events == art.events
    # Read kinds over the first read's kind byte (the first node, a read,
    # after the header, the tables and the pool), under every magic: the
    # retired event kinds among them.
    field = lambda i: int.from_bytes(SOURCE_KAT_ARTIFACT[8 + 4 * i : 12 + 4 * i], "little")
    first = 8 + 33 * 4 + 32 * (field(29) + field(30)) + 16 * field(5)
    assert SOURCE_KAT_ARTIFACT[first] == 16
    for magic in (b"MORPSA20", b"MORPSC20"):
        for kind in (1, 2, 5, 7, 8):
            b = bytearray(magic + SOURCE_KAT_ARTIFACT[8:])
            b[first + 1] = kind
            _refused(artifact.decode_tape, bytes(b), f"read kind {kind}")
    for magic in (b"MORPSA11", b"MORPSA12", b"MORPSC12", b"MORPSA13", b"MORPSC13", b"MORPSA14", b"MORPSC14", b"MORPSA15", b"MORPSC15", b"MORPSA16", b"MORPSC16", b"MORPSA17", b"MORPSC17", b"MORPSA18", b"MORPSC18", b"MORPSA19", b"MORPSC19"):
        for decode in (artifact.decode_tape, artifact.decode):
            _refused(decode, magic + SOURCE_KAT_ARTIFACT[8:], "retired format")
    for magic in (b"MORPSA10", b"MORPSC10", b"MORPSC11"):
        _refused(artifact.decode_tape, magic + SOURCE_KAT_ARTIFACT[8:], "bad magic")
    # The clear magic is a level's: the tape part decodes, the artifact not.
    clear = b"MORPSC20" + SOURCE_KAT_ARTIFACT[8:]
    assert artifact.decode_tape(clear)[0].mode is artifact.PADS_CLEAR
    _refused(artifact.decode, clear, "reads no Cap", "L1")
    # A committed cell is a source tape's, and no run gives it a value.
    art, _ = artifact.decode_tape(Z_CELL_KAT)
    assert art.nodes == [("z", 0)], art.nodes
    try:
        interp.run(art, [], [], Transcript(b"kat-toy"), interp.ListReplay([]))
        raise AssertionError("a check over a committed cell decided")
    except interp.Reject as e:
        assert "no value" in str(e), e


def test_padded_row_kat():
    """The relations section (verifier-artifact-format.md section 5;
    morps_core::interp's `the_padded_row_kat`): the toy's relation decodes
    under MORPSA20, and at the padded proof its constant and coefficients
    are the Rust's; constant + sum coef * pad vanishes at the committed
    pads, and not at a moved pad or a moved element. A deciding run reads
    only the constant: it accepts the proof at zero pads, with the source
    tape's outputs, and refuses the padded one."""
    from . import artifact, f128, interp

    art, end = artifact.decode_tape(PADDED_KAT_ARTIFACT)
    assert end == len(PADDED_KAT_ARTIFACT) and art.mode is artifact.PADS
    assert not any(n[0] == "truth" for n in art.nodes) and art.checks == []
    assert [[s for s, _ in terms] for _, terms in art.relations] == [[0, 1, 2]]

    def row(reads):
        return interp.run_level(art, [], [], Transcript(b"kat-toy"), interp.ListReplay(reads))[0][0]

    def at(r, pads):
        v = r[0]
        for slot, coef in r[1]:
            v ^= f128.mul(coef, pads[slot])
        return v

    reads = _kat_reads(PADDED_KAT_PROOF)
    assert row(reads) == PADDED_KAT_ROW, row(reads)
    assert at(row(reads), PADDED_KAT_PADS) == 0, "the honest row vanishes at the committed pads"
    assert at(row(reads), [PADDED_KAT_PADS[0] ^ 1] + PADDED_KAT_PADS[1:]) != 0, "a moved pad"
    moved = [reads[0], (0x0C, [reads[1][1][0], reads[1][1][1] ^ 1])]
    assert at(row(moved), PADDED_KAT_PADS) != 0, "a moved element"

    out = interp.run(art, [], [], Transcript(b"kat-toy"), interp.ListReplay(_kat_reads(SOURCE_KAT_PROOF)))
    assert out == SOURCE_KAT_OUTPUTS, out
    for proof in (PADDED_KAT_PROOF, SOURCE_KAT_PROOF[:-1] + bytes([SOURCE_KAT_PROOF[-1] ^ 1])):
        try:
            interp.run(art, [], [], Transcript(b"kat-toy"), interp.ListReplay(_kat_reads(proof)))
            raise AssertionError("a relation's constant that is not zero decided")
        except interp.Reject:
            pass


# A read of one clear element, then of two padded ones, then a squeeze: the
# tape part the refusals below edit.
_EVENTS = [("read_clear", 0x0F, 1), ("read", 0x0B, 2), ("squeeze",)]


def test_one_grammar_refusals():
    """Node kinds and the relations section's rules (morps_core::artifact's
    `one_grammar_round_trips_and_refuses`,
    `the_relations_section_round_trips_and_refuses`,
    `squares_collapse_and_mul_of_one_operand_is_refused`)."""
    from . import artifact

    def tape(**kw):
        return _tape_bytes(_EVENTS, **kw)

    def ok(**kw):
        art, end = artifact.decode_tape(tape(**kw))
        assert end == len(tape(**kw))
        return art

    def no(msg, **kw):
        _refused(artifact.decode_tape, tape(**kw), msg)

    m = [(3, 0), (3, 1)]
    # The square rule, on indices: equal operands refused.
    assert ok(nodes=m + [(6, 0, 1)]).nodes[2] == ("mul", 0, 1)
    no("itself", nodes=m + [(6, 1, 1)])
    # Kind 13's exponent, operand before it.
    for k in (2, 127):
        assert ok(nodes=m + [(13, 0, k)]).nodes[2] == ("frob", 0, k)
    for k in (0, 1, 128):
        no("Frobenius power", nodes=m + [(13, 0, k)])
    no("later node", nodes=[(13, 0, 2)])
    # The retired kinds, and a kind never assigned.
    no("node kind 10", nodes=[(10, 0)])
    no("node kind 11", nodes=[(11, 0, 0)])
    no("unknown node kind 7", nodes=[(7, 0)])
    no("node kind 12 (a pad atom) is retired", nodes=m + [(12, 1)])
    # G2, G3: the true value and the cell are a source tape's. A true value
    # places its read as a kind-3 node does.
    assert ok(nodes=m + [(14, 1)]).nodes[2] == ("truth", 1)
    assert ok(nodes=[(3, 0), (14, 1)]).events == _EVENTS
    no("named before its read", nodes=[(3, 0), (14, 2)])
    no("no kind-0 read reads", nodes=m + [(14, 0)])
    no("named before its read", nodes=m + [(14, 3)])
    # The linear node: its terms ascend, their coefficients nonzero, and a
    # product reads no constant.
    assert ok(nodes=m + [(15, [(0, 1), (1, 7)])]).nodes[2] == ("lin", ((0, 1), (1, 7)))
    no("do not ascend", nodes=m + [(15, [(1, 1), (0, 1)])])
    no("coefficient zero or one", nodes=m + [(15, [(0, 0)])])
    no("a linear node of no term", nodes=m + [(15, [])])
    no("product by a constant", nodes=m + [(0, 5), (6, 0, 2)])
    no("binary sum", nodes=m + [(5, 0, 1)])
    no("node kind 14", nodes=m + [(14, 1)], relations=[(0, [])])
    no("node kind 8", nodes=m + [(8, 0)], relations=[(0, [])])
    no("no z cells", nodes=m, z_cells=1, relations=[(0, [])])
    # The section: it sits between the checks and the outputs.
    art = ok(nodes=m, checks=[0], relations=[(0, [(1, 0), (2, 1)]), (1, [])], outputs=[1])
    assert (art.checks, art.relations, art.outputs) == ([0], [(0, [(1, 0), (2, 1)]), (1, [])], [1])
    # R1: the constant and each coefficient.
    no("relation node 99 out of range", nodes=m, relations=[(99, [])])
    no("relation node 99 out of range", nodes=m, relations=[(0, [(1, 99)])])
    # R2: a repeat and a descent.
    no("do not ascend", nodes=m, relations=[(0, [(1, 0), (1, 0)])])
    no("do not ascend", nodes=m, relations=[(0, [(2, 0), (1, 0)])])
    # R3: the clear element, and past the elements.
    for slot in (0, 3):
        no("no kind-0 read reads", nodes=m, relations=[(0, [(slot, 0)])])


def test_query_set_rules():
    """Section 3.1's query-set rules (morps_core::query::admit, the cases
    morps-snark's admission harness runs on a real level): a cap of two
    entries read, two query squeezes. Admitted; a read between the
    squeezes (Q1), the cap read after them (Q2), a query squeeze as a node
    (Q3), a grind successor that is a query (D), no query and a root past
    the elements (the shape, the bounds) are refused by name."""
    from . import artifact

    rd, sq = ("read", 0x04, 2), ("squeeze",)

    def ok(events, sets, **kw):
        artifact.decode_tape(_tape_bytes(events, sets=sets, matrices=[bytes(32)], **kw))

    def no(rule, events, sets, **kw):
        _refused(artifact.decode_tape, _tape_bytes(events, sets=sets, matrices=[bytes(32)], **kw), rule)

    ok([rd, rd, sq, sq], [_set((0, 4), (0, 2))])
    no("Q1 one message", [rd, rd, sq, ("read", 0x04, 1), sq], [_set((0, 4), (0, 2))])
    no("Q2 messages first", [("read", 0x04, 1), sq, sq, rd, rd], [_set((1, 5), (0, 2))])
    no("Q3 no field use", [rd, rd, sq, sq], [_set((0, 4), (0, 2))], nodes=[(3, 0), (3, 2), (2, 0), (2, 1)], outputs=[3])
    no("D distinct", [rd, rd, sq, sq, sq], [_set((0, 4), (1, 3), rows=2, point=(0,), fold_grind=1)])
    no("query set", [rd, rd, sq, sq], [_set((0, 4), (0, 0))])
    no("past the", [rd, rd, sq, sq], [_set((0, 6), (0, 2))])


def test_interp_nodes():
    """What the interpreter gives a node: Frob(a, k) is k squarings; a tape
    that names a pad or a committed cell is refused, reached by a root or
    not; a level run's relations at the run's values
    (morps_core::interp's `a_deciding_run_refuses_a_pad`)."""
    from . import artifact, f128, interp
    from .sponge import Transcript

    def run(events, reads, fn=interp.run, leaves=(), **kw):
        art = artifact.decode_tape(_tape_bytes(events, **kw))[0]
        return fn(art, list(leaves), [], Transcript(b"interp-test"), interp.ListReplay(reads))

    a = 0x1234_5678_9ABC_DEF0_0FED_CBA9_8765_4321
    want = a
    for _ in range(5):
        want = f128.mul(want, want)
    read = [("read", 0x04, 1)]
    assert run(read, [(0x04, [a])], nodes=[(3, 0), (13, 0, 5)], outputs=[1]) == [want]

    # A true value and a cell have no value: a tape that names one is refused.
    for atom, z in (((14, 0), 0), ((8, 0), 1)):
        for roots in ({"checks": [1]}, {"outputs": [1]}, {"outputs": [0]}):
            try:
                run(read, [(0x04, [a])], nodes=[(3, 0), atom], z_cells=z, **roots)
                raise AssertionError(f"{atom} decided")
            except interp.Reject as e:
                assert "no value" in str(e), e

    # A level run returns the relations at the run's values, a vanished
    # coefficient's term gone.
    rows, checks, outs = run(read, [(0x04, [a])], fn=interp.run_level, nodes=[(3, 0)], relations=[(0, [(0, 0)])], checks=[0], outputs=[0])
    assert rows == [(a, [(0, a)])] and checks == outs == [a]
    rows = run(read, [(0x04, [a])], fn=interp.run_level, nodes=[(3, 0), (0, 0)], relations=[(0, [(0, 1)])])[0]
    assert rows == [(a, [])]


# The toy level's row half: pcs.row_mle over a row of two (nu_c = 1).
_ROW_MLE = ("pcs.row_mle", [1, 0, 0, 2], 1)
# Its geometry record: seven u32, then the pattern of 2^b u16.
_GEOMETRY = _u32s(1, 3, 1, 3, 0, 0, 8) + (0).to_bytes(2, "little")


def _toy_query_set(padded):
    """The toy level's query set (L10; morps_pcs::ligero::protocol's
    verify_query_half at its smallest): the nonce read last, element 149,
    one query of 3 position bits, a column of one row (no row round, so the
    fold's point is empty), salted at the padded mode, a path of one level
    to the cap of four. Returns its events and its bytes."""
    events = [("read_clear", 0x32, 1), ("squeeze",)]
    return events, _set((0, 8), (1, 2), log_domain=3, salted=int(padded), message=(147, 149))


def _toy_level(magic=b"MORPSA20", relations=None, row_mle=_ROW_MLE, level=None, app=(0, 0, 0), walk=(8, [9]), groups=None):
    """A level artifact by hand: the cap of four entries, twelve padded elements,
    the opening's switch reads (width 128), its row of two and the row
    half's calls; two relations of three and nine terms, none at the clear
    mode; the query set (`_toy_query_set`); then the groups (default one
    stand-in group of five children at the level's own mode), the
    application `app` (default none), the walk `(eval_slot, block_slots)`
    and `level` (default the geometry record)."""
    padded = magic == b"MORPSA20"
    if groups is None:
        groups = [(0xFFFFFFFF, 5, 0 if padded else 1, 0)]
    events = [("read_clear", 0x33, 2)] * 4 + [("read", 0x0B, 3)] * 4 + [("squeeze",)]
    events += [("read_clear", 0x35, 7)] + [("read_clear", 0x30, 8)] * 15 + [("read_clear", 0x31, 2)]
    row_half = [row_mle]
    events += [("call",)] * len(row_half)
    query, sets = _toy_query_set(padded)
    if relations is None:
        relations = [(0, [(t, 0) for t in k] if padded else []) for k in (range(8, 11), range(11, 20))]
    tape = _tape_bytes(events + query, nodes=[(0, 1)], calls=row_half, relations=relations, magic=magic, matrices=[bytes(32)], sets=[sets])
    grp = _u32s(len(groups)) + b"".join(_u32s(*g) for g in groups)
    return tape + grp + _u32s(*app) + _u32s(walk[0], len(walk[1]), *walk[1]) + (_GEOMETRY if level is None else level)


def test_level_part():
    """The level part on a toy level at both magics (the Python column of
    rules L1, L9, L10, L11, L13, L14, L16 and Truncated; morps-snark's
    `every_rule_refuses`): it decodes, and each rule refuses its field
    moved."""
    from . import artifact

    for magic in (b"MORPSA20", b"MORPSC20"):
        padded = magic == b"MORPSA20"
        data = _toy_level(magic)
        art = artifact.decode(data)
        assert isinstance(art, artifact.LevelArtifact) and art.mode is artifact.MODES[magic]
        assert art.level.arity == 5 and len(art.relations) == 2
        assert art.level.application == (0, 0, 0)
        assert artifact.decode(_toy_level(magic, app=(3, 1, 4))).level.application == artifact.Application(3, 1, 4)
        # L13: no application has one encoding; an application's hashes are
        # a power of two of at least 4, its selector one lane and its block of u32 rows.
        for app in ((1, 0, 0), (0, 1, 0), (0, 0, 3), (0, 0, 2), (0, 0, 1), (0, 7, 4), (25, 6, 4)):
            _refused(artifact.decode, _toy_level(magic, app=app), "the application", "L13")
        # L14: the walk's slots name padded elements, none twice.
        assert art.level.walk == artifact.Walk(8, [9])
        _refused(artifact.decode, _toy_level(magic, walk=(0, [9])), "no kind-0 read reads", "L14")
        _refused(artifact.decode, _toy_level(magic, walk=(8, [8])), "twice", "L14")
        # L16: a group of at least one child, its mode a mode, its role NONE
        # exactly at no capacity.
        word = 0 if padded else 1
        assert art.level.groups == [artifact.Group(artifact.ROLE_NONE, 5, word, 0)]
        two = artifact.decode(_toy_level(magic, groups=[(0, 2, 1, 7), (1, 3, 0, 9)])).level
        assert two.arity == 5 and two.groups[1] == artifact.Group(1, 3, 0, 9)
        assert artifact.decode(_toy_level(magic, groups=[])).level.arity == 0
        _refused(artifact.decode, _toy_level(magic, groups=[(0, 0, word, 7)]), "of no child", "L16")
        _refused(artifact.decode, _toy_level(magic, groups=[(0, 1, 2, 7)]), "is no mode", "L16")
        _refused(artifact.decode, _toy_level(magic, groups=[(0, 1, word, 0)]), "at a capacity", "L16")
        _refused(artifact.decode, _toy_level(magic, groups=[(artifact.ROLE_NONE, 1, word, 3)]), "at a capacity", "L16")
        assert art.level.opening == artifact.Opening(n_rows=1, log_domain=3, n_queries=1, grind_bits=0, fold_grind_bits=0)
        tape_end = artifact.decode_tape(data)[1]
        _refused(artifact.decode, data[:tape_end], "truncated", "Truncated")
        _refused(artifact.decode, data[:-1], "truncated", "Truncated")
        _refused(artifact.decode, data + b"\x00", "bytes after", "L9")
        _refused(artifact.decode, _toy_level(magic, level=_u32s(1, 3, 1, 3, 8, 8, 1)), "2^8", "Truncated")
        # L11 on the row: a piece past the row of two, nu_c not its cube.
        _refused(artifact.decode, _toy_level(magic, row_mle=("pcs.row_mle", [1, 0, 1, 2], 1)), "past the row", "L11")
        _refused(artifact.decode, _toy_level(magic, row_mle=("pcs.row_mle", [2, 0, 0, 2], 2)), "cube the pieces end in", "L11")
        if padded:
            # L11 on the relations: a slot named by both.
            _refused(artifact.decode, _toy_level(relations=[(0, [(t, 0) for t in range(8, 11)]), (0, [(t, 0) for t in range(10, 20)])]), "two relations name one slot", "L11")


def test_manifest_kat():
    """**The family manifest's KAT** (docs/family-key.md sections 2, 3):
    the bytes and the key of the manifest of [1]*32, [2]*32, [3]*32, as
    morps_artifact::family's `a_manifest_round_trips_and_its_key_is_pinned`
    pins them; a family of one is keyed by its manifest; each refusal by
    its rule."""
    from . import family

    hashes = [bytes([b] * 32) for b in (1, 2, 3)]
    data = family.encode(hashes)
    assert family.decode(data) == hashes and len(data) == 12 + 96
    assert family.key(data).hex() == "449a4c2d3ad697ebaa7b1bbe9ef455b62f8f13b9ae8b7c4cb95d20ee40cffff2"
    assert family.key(family.encode([hashes[1]])) != hashes[1], "a family of one is keyed by its manifest"

    def rule(b):
        try:
            family.decode(b)
        except family.ManifestError as e:
            return e.rule
        raise AssertionError("accepted")

    assert rule(b"MORPSF02" + data[8:]) == "F1"
    assert rule(data[:10]) == "F1" and rule(data[:-1]) == "F1" and rule(data + b"\0") == "F1"
    assert rule(family.MAGIC + bytes(4)) == "F1"
    assert rule(family.encode([hashes[0], hashes[1], hashes[0]])) == "F2"


if __name__ == "__main__":
    test_transcript_kats()
    test_grind_kat()
    test_fresh_sponge_hash_format()
    test_leaf_identities()
    test_row_mle_kat()
    test_proof_file_codec()
    test_fold_nonce_reads()
    test_modes()
    test_inputs_are_the_public_item()
    test_source_tape_kat()
    test_padded_row_kat()
    test_one_grammar_refusals()
    test_query_set_rules()
    test_interp_nodes()
    test_level_part()
    test_manifest_kat()
    print(
        "all KATs pass (transcript vectors, the grind, the fresh-sponge "
        "message format, leaf identities, pcs.row_mle, "
        "the MORPSP01 codec at both modes, a fold nonce, the modes, "
        "the inputs as the public item, the source tape, the padded row, the one grammar's refusals, the query-set rules, "
        "the interpreter's nodes, the level part's rules on a toy level, the family manifest)"
    )
