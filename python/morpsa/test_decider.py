"""Tests of the second decider (interp.Decider, loader.py).

    cargo run --release -p morps-snark --example emit_fixtures
    cargo run --release -p morps-snark --example emit_decider_proofs
    python3 -m morpsa.test_decider [--math galois] [--shapes S2 Clear ...] [--no-sweep]

Every shape under python/fixtures/decider/: Python accepts its honest
MORPSP01 proof, ending on the challenge Rust's decider ends on, and reaches the
Rust decider's verdict and kind of refusal on each proof of the sampled tamper
sweep (morps_core::testing::tamper; agree.py), wire mutations at every shape and
the dishonest prover's lies at the deployed and clear levels. Then the refusals by name: the
proof-file negative table of docs/proof-format.md section 10 and the level part's
rules of docs/verifier-artifact-format.md section 11, on the real files; the
decider's own refusals (key, label, state, an unknown artifact); a family of
two roles' directory refusals (test_family_dir); the honest deployed and
family files' pinned digests.
"""

import argparse
import hashlib
import os
import pathlib
import sys

from . import agree, artifact, f128, interp, leaves, loader, proof

FIXTURES = pathlib.Path(__file__).resolve().parent.parent / "fixtures" / "decider"

# The proof files' pins: SHA3-256 of each shape's `honest.morpsp` that
# emit_decider_proofs writes, pinned here alone. They move when the wire
# moves.
PROOF_FILE_KATS = {
    "Deployed128": "05d07b29fc570eaf92b7de49ccc379cb32bb2366c23602b6c7dceb4da437fc8a",
    "Clear": "00fed05a1bcb297fb2604476f04740a950b8614bbbc11ddf06df65608a248972",
    "AP-A0": "c56fd7789f196d7ce8650ba31d2bdc523259caf77a17c5c540e6a3664f238653",
    "AP-P1": "80951975fedf641aedcaa7fd6b667601994213ba3078c3faf8be13e22a0e0021",
    "AP-A2": "3f50f7710fe69b465e991e797eb148af20e47d7fe88ba00ed87c9243b4692781",
    "AP-P3": "03b6b4c05c2d72a96d4a9965ce09cb9a6165ba4329d5b753b068bb031160bf9e",
}
# The artifacts' SHA3-256: the clear one morps-decider's
# `CLEAR_ARTIFACT_KAT`, the family {A, P}'s `A` and `P`.
ARTIFACT_KATS = {
    "Clear": "810fd26e35e5bc544120a71173cba520fa10e40ed166c2218dff973d91a000f5",
    "AP-A2": "39a6ec835b48b49013eadd1a91e8600dbf6084bbd5619d397884fbd961f466bf",
    "AP-P3": "52cf8b6aaf07eff19ddeeb2ab6dffb879d45b324e076121603123e6821972c7a",
}


def _shape_files(d):
    """(artifact bytes, proof bytes, index) of one shape directory."""
    arts, carts, proofs, _ = loader.read_dir(d)
    data = proofs["honest.morpsp"]
    return arts[bytes(data[8:40]).hex() + ".morpsa"], data


def _refused(fn, want, what=None):
    """None if fn() raises `want` (for Truncated, in section `what`);
    otherwise what happened instead."""
    try:
        fn()
    except want as e:
        if what is not None and getattr(e, "what", None) != what:
            return f"{type(e).__name__}({e}), want the {what}"
        return None
    except (proof.FileError, interp.Reject) as e:
        return f"{type(e).__name__}({e}), want {want.__name__}"
    return f"accepted, want {want.__name__}"


def _check(name, got):
    if got is not None:
        raise AssertionError(f"{name}: {got}")


def proof_cases(data, art, positions, after):
    """(name, thunk, expected error, section) for one proof file: the
    parse-level negatives against `decode`, the hash-level ones against
    `verify_transcript` (docs/proof-format.md section 10's table)."""
    pf = proof.decode(data, art)
    head = 8 + 32 + 4 + len(pf.header.public) + 4 + len(pf.header.label)
    shape = proof.FileShape(art)
    opening = shape.record
    count = head + shape.stream_bytes()
    n = len(positions)
    column = shape.column_bytes()
    siblings = count + 4 + n * column
    L = shape.path_len()
    end = siblings + n * L * 32

    def dec(b):
        return lambda: proof.decode(bytes(b), art)

    def ver(b):
        return lambda: proof.verify_transcript(bytes(b), art, after)

    def flip(at, bit=1):
        b = bytearray(data)
        b[at] ^= bit
        return b

    def with_count(k):
        b = bytearray(data)
        b[count : count + 4] = k.to_bytes(4, "little")
        return b

    T, Tail = proof.Truncated, proof.BadTail
    label_len = len(pf.header.label)
    cuts = [
        (0, proof.BadMagic, None), (4, proof.BadMagic, None),
        (8, T, "artifact hash"), (20, T, "artifact hash"),
        (40, T, "public item's length"), (42, T, "public item's length"),
        (44, T, "public item"), (60, T, "public item") if len(pf.header.public) > 16 else (44, T, "public item"),
        (head - label_len - 4, T, "label's length"), (head - label_len - 2, T, "label's length"),
        (head - label_len, T, "label"), (head - 1, T, "label"),
        (head, T, "stream"), (head + 17, T, "stream"), (count - 16, T, "stream"), (count - 1, T, "stream"),
        (count, T, "column count"), (count + 2, T, "column count"),
        (count + 4, Tail, None), (count + 4 + 16, Tail, None), (count + 4 + 16 + column // 2, Tail, None),
        (siblings - 1, Tail, None), (siblings, Tail, None), (siblings + 32, Tail, None), (end - 1, Tail, None),
    ]
    # The deferred outputs (section 3.8): their count, then that many
    # elements; a file without them ends at the siblings.
    if pf.deferred:
        cuts += [(end + 2, T, "deferred outputs' count"), (end + 4, proof.BadDeferred, None), (len(data) - 1, proof.BadDeferred, None)]
    cases = [(f"cut-at-{c}", dec(data[:c]), err, what) for c, err, what in cuts]
    cases += [
        ("magic-byte", dec(flip(0)), proof.BadMagic, None),
        ("one-byte-more", dec(data + b"\x00"), *((proof.BadDeferred, None) if pf.deferred else (T, "deferred outputs' count"))),
        ("another-artifact", dec(flip(8)), proof.WrongArtifact, None),
        ("public-of-33", dec(bytearray(data[:40]) + (33).to_bytes(4, "little") + data[44:]), proof.BadPublic, None),
        ("nonce-byte-8", dec(flip(count - 8)), proof.BadNonce, None),
        ("n-zero", dec(with_count(0)), proof.BadCount, None),
        ("n-past-n_queries", dec(with_count(opening.n_queries + 1)), proof.BadCount, None),
    ]
    if n < opening.n_queries:
        cases.append(("n-past-its-bytes", dec(with_count(n + 1)), Tail, None))
    # One column fewer, the file cut to match: it parses, and the
    # verifier's positions refuse it ("shape").
    short = with_count(n - 1)
    short = short[: count + 4 + (n - 1) * column] + short[siblings : siblings + (n - 1) * L * 32]
    cases.append(("n-below-the-derived", ver(short), proof.Positions, None))
    # The trailer is never absorbed: the Merkle walk refuses it. A clear
    # file's columns carry no salt.
    salt = shape.salt_bytes
    if salt:
        cases.append(("salt-byte", ver(flip(count + 4 + 3)), proof.Merkle, None))
    cases += [
        ("payload-byte", ver(flip(count + 4 + salt + column // 3)), proof.Merkle, None),
        ("last-payload-byte", ver(flip(siblings - 1, 0x80)), proof.Merkle, None),
        ("sibling-byte", ver(flip(siblings + 32 * L + 5)), proof.Merkle, None),
    ]
    # The query nonce's low bit moved, and the walk's own end handed in as
    # `after`, so the lockstep holds: the grind refuses it (the query
    # challenges moved with the nonce, and clear their bits one time in
    # 2^grind_bits; at these fixtures they do not).
    if opening.grind_bits:
        unground = flip(count - 16)
        _, own_end = proof._walk(art, proof.decode(bytes(unground), art))
        cases.append(("unground-nonce", lambda: proof.verify_transcript(bytes(unground), art, own_end), proof.Grind, None))
    # The stream, the label and the public item are absorbed: the walk
    # leaves lockstep with the Rust verifier.
    reads = pf.reads
    first = head + 16 * sum(len(v) for t, v in reads if t == proof.TAG_CAP)
    cases += [
        ("cap-element", ver(flip(head + 16 * 5 + 2)), proof.Lockstep, None),
        ("first-element-past-the-cap", ver(flip(first)), proof.Lockstep, None),
        ("mid-stream-element", ver(flip(head + (count - head) // 2, 0x40)), proof.Lockstep, None),
        ("label-byte", ver(flip(head - 1)), proof.Lockstep, None),
        ("public-byte", ver(flip(44 + 3)), proof.Lockstep, None),
    ]
    # Two adjacent messages of different kinds exchanged: the same bytes
    # and the same length, so the file parses; the verifier absorbs each
    # under the tag its own schedule names. A pair whose exchange leaves
    # the bytes (zeros beside zeros) is passed over.
    at = head
    for i in range(len(reads) - 1):
        (ta, va), (tb, vb) = reads[i], reads[i + 1]
        a, b = 16 * len(va), 16 * len(vb)
        swapped = bytearray(data)
        swapped[at : at + a + b] = data[at + a : at + a + b] + data[at : at + a]
        if ta != proof.TAG_CAP and ta != tb and swapped != data:
            cases.append((f"exchanged-{ta:#04x}-{tb:#04x}", ver(swapped), proof.Lockstep, None))
            break
        at += 16 * len(va)
    else:
        raise AssertionError("no two adjacent messages of different kinds")
    return cases


def pads_level_cases(data):
    """(name, bytes, rule) for one level's artifact (MORPSA20 or
    MORPSC20): the mutations of its level part the Python column checks,
    each refused by the rule the Rust's Artifact::decode names (None:
    the tape part's refusal, Rust's Rule::Tape) -- morps-snark's
    tests/proof_format/morpsa13.rs `every_rule_refuses` and the cross-mode
    ones of morps-decider's `a_clear_proof_is_decided_from_its_files`."""
    art = artifact.decode(data)
    r = artifact._Rdr(data)
    artifact._tape(r, data)
    level = r.pos
    other = artifact.PADS_CLEAR if art.mode is artifact.PADS else artifact.PADS
    # The groups, then the application, the walk and the geometry record.
    put = lambda at, v: data[:at] + v.to_bytes(4, "little") + data[at + 4 :]
    app = level + 4 + 16 * len(art.level.groups)
    geo = app + 20 + 4 * int.from_bytes(data[app + 16 : app + 20], "little")
    groups = [("a group of no child", put(level + 8, 0), "L16"), ("a group's mode no mode", put(level + 12, 2), "L16")] if art.level.groups else []
    return groups + [
        ("the tape part alone", data[:level], "Truncated"),
        ("a trailing byte", data + b"\x00", "L9"),
        ("a cut geometry record", data[:-1], "Truncated"),
        ("a pattern of 2^8", put(geo + 16, 8), "Truncated"),
        ("the walk's evaluation on the cap", put(app + 12, 0), "L14"),
        ("an application of three hashes", put(app + 8, 3), "L13"),
        (f"relabelled {other}", other.magic + data[8:], "L10"),
        ("relabelled MORPSA11", b"MORPSA11" + data[8:], None),
        ("a magic of no mode", b"MORPSX09" + data[8:], None),
    ]


def query_set_cases(art):
    """(name, edit, what the refusal names) for L10's ties of the query set
    to the tape's reads, each edit of the decoded artifact's set refused by
    `artifact.opening_of` as L10 -- morps-snark's pads::tests
    `the_query_set_is_the_tapes`, less its matrix (which Python does not
    read) and its MAX_LOG case (the tape part's)."""
    (q,) = art.query_sets
    return [
        ("the root off the Cap reads", q._replace(root=range(q.root.start + 1, q.root.stop + 1)), "its root is"),
        ("the message off the UBar reads", q._replace(message=range(q.message.start - 1, q.message.stop - 1)), "its message is"),
        ("a fold at alpha reversed", q._replace(point=list(reversed(q.point))), "not the row rounds"),
    ]


def test_query_set_ties(art_bytes):
    """query_set_cases on one shape's honest artifact."""
    for case, edited, why in query_set_cases(artifact.decode(art_bytes)):
        art = artifact.decode(art_bytes)
        art.query_sets = [edited]
        try:
            artifact.opening_of(art)
            raise AssertionError(f"{case}: admitted, want L10")
        except artifact.ArtifactError as e:
            assert e.rule == "L10" and why in str(e), f"{case}: {e.rule} ({e}), want L10 naming {why!r}"


def test_row_half_counts(art_bytes):
    """L11's input count: pcs.row_mle's point one coordinate short
    (morps-decider's `the_row_halfs_params_bind_the_run`, the same edit),
    refused by `artifact._l11` naming the call."""
    for cid, why in (("pcs.row_mle", "pcs.row_mle's point"),):
        art = artifact.decode(art_bytes)
        at = [i for i, c in enumerate(art.calls) if c[0] == cid]
        if not at:
            continue
        _, param, args, n_out, matrix = art.calls[at[0]]
        art.calls[at[0]] = (cid, param, list(args)[:-1], n_out, matrix)
        try:
            artifact._l11(art)
            raise AssertionError(f"{cid} one short: admitted, want L11")
        except artifact.ArtifactError as e:
            assert e.rule == "L11" and str(e).startswith(why), f"{cid} one short: {e.rule} ({e})"


def test_named_refusals(d):
    """Section 10's tables on one shape's honest files."""
    art_bytes, data = _shape_files(d)
    test_query_set_ties(art_bytes)
    test_row_half_counts(art_bytes)
    art = artifact.decode(art_bytes)
    for case, mutated, rule in pads_level_cases(art_bytes):
        try:
            artifact.decode(mutated)
            raise AssertionError(f"{case}: accepted, want {rule}")
        except artifact.ArtifactError as e:
            assert e.rule == rule, f"{case}: {e.rule} ({e}), want {rule}"
    pf = proof.decode(data, art)
    assert proof.encode(pf, art) == data, "encode(decode(b)) != b"
    label, state, after_hex, _ = agree.read_index(d)
    after = int(after_hex, 16)
    positions = proof.verify_transcript(data, art, after)
    for case, thunk, want, what in proof_cases(data, art, positions, after):
        _check(case, _refused(thunk, want, what))
    # The deferred outputs are unauthenticated (section 3.8): one moved,
    # the verdict is the honest one.
    if pf.deferred:
        moved = bytearray(data)
        moved[-1] ^= 0x10
        assert proof.verify_transcript(bytes(moved), art, after) == positions, "a deferred output moved the verdict"
    return len(pads_level_cases(art_bytes))


def test_decider_refusals(d):
    """The decider's own refusals, on the honest proof."""
    decider, keys = loader.decider_for(d)
    _, data = _shape_files(d)
    label, (kind, k), after, _ = agree.read_index(d)
    data = bytes(data)

    honest_role = decider.role_of(data)

    def decide(b, lab=label, dk=kind, dk_k=k, role=honest_role):
        return lambda: decider.decide(b, lab, role, dk, dk_k)

    assert f"{decide(data)().transcript.challenge():032x}" == after, "the decider ends on Rust's sponge"
    _check("unknown artifact", _refused(decide(data[:8] + bytes(32) + data[40:]), interp.UnknownArtifact))
    _check("another label", _refused(decide(data, lab=label + b"x"), interp.LabelMismatch))
    _check("another role", _refused(decide(data, role=honest_role + 1), interp.RoleMismatch))
    if kind == interp.STATE_KEY_ONLY:
        _check("a state the caller asks of a key-only proof", _refused(decide(data, dk=interp.STATE_ANY, dk_k=""), interp.StateMismatch))
    else:
        _check("KeyOnly on a chained proof", _refused(decide(data, dk=interp.STATE_KEY_ONLY, dk_k=""), interp.StateMismatch))
        _check("another state", _refused(decide(data, dk=interp.STATE_IS, dk_k="11" * 32), interp.StateMismatch))
    # A public item whose key is no admitted family's: a level run under
    # another key, before anything runs.
    pl = int.from_bytes(data[40:44], "little")
    bad_key = bytearray(data)
    bad_key[44] ^= 1
    _check("a public key no admitted family has", _refused(decide(bytes(bad_key)), interp.KeyMismatch))
    # Network parameters (docs/network-parameters.md section 4.2): a caller
    # expecting one is refused by name, and a header carrying one more than
    # the role's is refused at its length, both before anything runs.
    _check("other parameters", _refused(lambda: decider.decide(data, label, honest_role, kind, k, params=bytes(16)), interp.ParamsMismatch))
    if pl == 64:
        longer = data[:40] + (80).to_bytes(4, "little") + data[44:76] + bytes(16) + data[76:]
        _check("a public item longer than the role's", _refused(decide(longer), proof.BadPublic))
    if pl == 64:
        bad_state = bytearray(data)
        bad_state[44 + 32] ^= 1
        _check("a tampered state moves the sponge", _refused(decide(bytes(bad_state), dk=interp.STATE_ANY, dk_k=""), interp.Reject))
    # What the level hands on is decided (interp.undecided, Rust's
    # Error::Undecided): the honest artifact's outputs are, and one moved
    # onto a sent element or onto the opening's row claim is not.
    artifacts, _, _, manifests = loader.read_dir(d)
    art = artifact.decode(artifacts[data[8:40].hex() + ".morpsa"])
    assert interp.undecided(art) is None, "the honest artifact hands on only what its run computes"
    row_mle = next(i for i, c in enumerate(art.calls) if c[0] == "pcs.row_mle")
    for node, reads in [(("msg", 0), "a sent element"), (("leaf", row_mle, 0), "a call no file answers")]:
        art.nodes.append(node)
        art.outputs[-1] = len(art.nodes) - 1
        got = interp.undecided(art)
        assert got == (len(art.outputs) - 1, reads), f"an output moved onto {reads}: {got}"
    # The store: a matrix the artifact names that the store lacks.
    empty = interp.Decider(loader.cart.MatrixStore())
    loader.admit_dir(empty, artifacts, manifests)
    _check("a matrix no file holds", _refused(lambda: empty.decide(data, label, honest_role, kind, k), interp.Setup))


def test_family_dir(d):
    """A family of two roles' directory refusals, on the honest proof
    (docs/family-key.md section 11, tests 1, 2, 4-6; morps-snark's
    `decided_from_its_family_dir` over the same files): the other role
    stated, the header's key replaced by the artifact's hash, the directory
    without role 0's artifact, with an artifact no manifest names, and with
    the manifest under another name. Returns whether the family has two roles."""
    artifacts, carts, proofs, manifests = loader.read_dir(d)
    (roles,) = [loader.family.decode(m) for m in manifests.values()]
    if len(roles) < 2:
        return False
    data = bytes(proofs["honest.morpsp"])
    label, (kind, k), _, _ = agree.read_index(d)
    decider, _ = loader.decider_for(d)
    role = decider.role_of(data)
    _check("the other role", _refused(lambda: decider.decide(data, label, 1 - role, kind, k), interp.RoleMismatch))
    _check("the artifact's hash as the key", _refused(lambda: decider.decide(data[:44] + data[8:40] + data[76:], label, role, kind, k), interp.KeyMismatch))

    def admitted(arts, mans):
        loader.admit_dir(interp.Decider(loader.cart.MatrixStore(carts.items())), arts, mans)

    def refused(arts, mans, rule):
        try:
            admitted(arts, mans)
            return f"admitted, want {rule}"
        except interp.FamilyError as e:
            return None if e.rule == rule else f"{e.rule} ({e}), want {rule}"

    without = {n: b for n, b in artifacts.items() if n != roles[0].hex() + ".morpsa"}
    extra = artifacts[roles[0].hex() + ".morpsa"] + b"\x00"
    _check("a directory without role 0", refused(without, manifests, "MissingRole"))
    _check("an artifact no manifest names", refused({**artifacts, artifact.hash_bytes(extra).hex() + ".morpsa": extra}, manifests, "NotInFamily"))
    _check("a manifest under another name", refused(artifacts, {"0000.morpsf": m for m in manifests.values()}, "BadName"))
    return True


def test_contraction_boxes():
    """A contraction's boxes are affine maps: a zero stride and a box that
    is not injective are refused (morps-decider's
    a_contraction_refuses_a_box_that_is_not_a_map, the same params)."""
    for what, param in [("a zero stride", [3, 1, 3, 0, 1, 1, 7, 3, 1, 3, 0, 1, 1, 4, 2, 0]),
                        ("a box hitting a cell twice", [3, 1, 3, 0, 1, 1, 7, 3, 1, 3, 0, 2, 0, 2, 1, 1, 0, 2, 1, 1])]:
        _check(what, _refused(lambda: leaves.FixedContract(None, param, 5), leaves.ShapeError))


def run_sweep(dirs, jobs):
    ok = True
    for d in dirs:
        rec, got = agree.agree_dir(d, d, jobs)
        agree.write_tsv(d, got)
        name = os.path.basename(d)
        print(f"  {name:12} {rec['n']:4} proofs, {rec['accepted']} accepted, {rec['refused']} refused, "
              f"{len(rec['disagree'])} disagree with Rust; honest decide {rec['honest_s']:.1f} s CPU")
        if rec["disagree"] or rec["wrong_after"] or rec["setups"]:
            ok = False
            print(f"    disagreements {rec['disagree'][:5]} after {rec['wrong_after']} setups {rec['setups'][:5]}")
        # A lie in ū's query padding: only the fold against Enc(ū) refuses it.
        fold = "QueryReject:pcs query"
        for row in got:
            if row[0] in rec["fold_lies"] and row[3] != fold:
                ok = False
                print(f"    {row[0]}: the fold lie was refused by {row[3]}, not the fold")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--math", choices=["galois"])
    ap.add_argument("--shapes", nargs="*", default=None)
    ap.add_argument("--no-sweep", action="store_true")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    if a.math:
        print("math backend:", f128.use_galois())
    if not FIXTURES.is_dir():
        sys.exit("run emit_fixtures, then emit_decider_proofs: python/fixtures/decider is absent")
    names = a.shapes if a.shapes is not None else sorted(os.listdir(FIXTURES))
    dirs = [str(FIXTURES / n) for n in names]
    test_contraction_boxes()
    for d in dirs:
        n = test_named_refusals(d)
        test_decider_refusals(d)
        two = test_family_dir(d)
        print(f"  ok named refusals, decider refusals{', family refusals' if two else ''} on {os.path.basename(d)} ({n} artifact mutations)")
    for name, digest in PROOF_FILE_KATS.items():
        d = FIXTURES / name
        if d.is_dir():
            got = hashlib.sha3_256((d / "honest.morpsp").read_bytes()).hexdigest()
            assert got == digest, f"{name}: the proof file's SHA3-256 moved"
    for name, digest in ARTIFACT_KATS.items():
        d = FIXTURES / name
        if d.is_dir():
            art = _shape_files(str(d))[0]
            assert hashlib.sha3_256(art).hexdigest() == digest, f"{name}: the artifact's SHA3-256 moved"
    if a.no_sweep:
        print("test_decider: named tests passed (sweep not run)")
        return 0
    if not run_sweep(dirs, a.jobs):
        return 1
    print("test_decider: all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
