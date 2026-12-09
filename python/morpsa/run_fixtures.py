"""Differential runner: the Python interpreter against the Rust
fixtures.

    cargo run -p morps-snark --example emit_fixtures --release
    python3 -m morpsa.run_fixtures [--math galois]      (from python/)

Every verdict and every output value must equal the Rust verifier's.
Every case runs under its artifact's key: the transcript absorbs the
label, then the artifact's hash. Each artifact names its leaf set
(`"leaves"`, read by `leaves.leaves_for`).
With --math galois, field multiplication comes from the external
`galois` package.

Then the proof files (docs/proof-format.md section 9): the deployed
padded levels under `fixtures/proofs/`, and a clear level under
`fixtures/clear/` (docs/zk-pads.md section 8), each directory with its own
`proofs.json`. Each level's artifact (MORPSA20 or MORPSC20) decodes at
the mode its magic names, its opening record is the one the index names,
and each Rust-side mutation of its level part the Python column of
section 11 can check -- the other mode's magic among them -- is refused
by the rule that names it (`pads_level_cases`); each MORPSP01 file decodes
against its artifact and re-encodes to itself, verify_transcript checks
every hash in it and ends on the Rust verifier's `after`, and each
mutation of section 10's negative table is refused by the rule that
names it (`proof_files`). Pinned (`PROOF_FILE_KATS`, `ARTIFACT_KATS`):
the deployed w = 128 file's SHA3-256 (docs/proof-format.md section 10),
which only this file pins, and the clear level's artifact and file, the
digests morps-decider's
`a_clear_proof_is_decided_from_its_files` pins.
"""

import hashlib
import json
import pathlib
import sys

from . import artifact, f128, interp, leaves, proof
from .sponge import Transcript
from .test_decider import _refused, pads_level_cases, proof_cases

FIXTURES = pathlib.Path(__file__).resolve().parent.parent / "fixtures"

# The fixture directories, each with a proofs.json: the deployed padded
# levels, the clear level, and the family {A, P}'s chain.
PROOF_DIRS = ("proofs", "clear", "family")

# The proof files' KATs: SHA3-256 of the file emit_fixtures writes. The
# deployed one and the family {A, P}'s chain proofs are pinned here and in
# test_decider alone; the clear one is morps-decider's
# `CLEAR_PROOF_FILE_KAT`. They move when the wire moves.
PROOF_FILE_KATS = {
    "deployed-w128": "05d07b29fc570eaf92b7de49ccc379cb32bb2366c23602b6c7dceb4da437fc8a",
    "clear": "00fed05a1bcb297fb2604476f04740a950b8614bbbc11ddf06df65608a248972",
    "ap-a0": "c56fd7789f196d7ce8650ba31d2bdc523259caf77a17c5c540e6a3664f238653",
    "ap-p1": "80951975fedf641aedcaa7fd6b667601994213ba3078c3faf8be13e22a0e0021",
    "ap-a2": "3f50f7710fe69b465e991e797eb148af20e47d7fe88ba00ed87c9243b4692781",
    "ap-p3": "03b6b4c05c2d72a96d4a9965ce09cb9a6165ba4329d5b753b068bb031160bf9e",
}

# The artifacts' KATs: SHA3-256 of the artifact file, the clear one as
# morps-decider's `CLEAR_ARTIFACT_KAT` pins it; `A`'s and `P`'s by a proof
# of each.
ARTIFACT_KATS = {
    "clear": "810fd26e35e5bc544120a71173cba520fa10e40ed166c2218dff973d91a000f5",
    "ap-a2": "39a6ec835b48b49013eadd1a91e8600dbf6084bbd5619d397884fbd961f466bf",
    "ap-p3": "52cf8b6aaf07eff19ddeeb2ab6dffb879d45b324e076121603123e6821972c7a",
}


def proof_files():
    """The MORPSP01 fixtures of every directory, and admission's negative
    cases beside them: returns the failure count."""
    return sum(proof_dir(FIXTURES / d) + admission_dir(FIXTURES / d) + family_dir(FIXTURES / d) for d in PROOF_DIRS)


def refused_as(err, rule):
    """Whether a refusal is `rule`'s: a level rule by its name, a query-set
    rule of the tape part by the name its message carries -- what
    morps_snark::testing::admission::refused_by_name holds Rust to."""
    return err.rule == rule or (err.rule is None and f"{rule}:" in str(err))


def admission_dir(root):
    """A directory's `admission/` (emit_fixtures' write_admission): each
    edited artifact, which Rust refuses under its rule, refused by Python
    under the same one. Returns the failure count."""
    index = root / "admission" / "cases.json"
    if not index.exists():
        print(f"FAIL {root.name}: no {index} (run emit_fixtures)")
        return 1
    failures = 0
    for c in json.loads(index.read_text())["cases"]:
        try:
            artifact.decode((root / "admission" / c["file"]).read_bytes())
            print(f"FAIL {root.name}/admission/{c['name']}: accepted, want {c['rule']}")
            failures += 1
        except artifact.ArtifactError as err:
            if refused_as(err, c["rule"]):
                print(f"ok   {root.name}/admission/{c['name']}: {c['rule']}")
            else:
                print(f"FAIL {root.name}/admission/{c['name']}: {err.rule} ({err}), want {c['rule']}")
                failures += 1
    return failures


def family_dir(root):
    """A directory's families (docs/family-key.md section 7): the directory
    admits as its manifests' families (loader.decider_for), and each case of
    `admission/families/` (emit_fixtures' write_family_admission), which
    Rust's decider refuses under its rule, is refused by Python's under the
    same one. Returns the failure count."""
    from . import cart, family, loader

    try:
        _, keys = loader.decider_for(root)
        print(f"ok   {root.name}/families: {len(keys)} admitted")
    except Exception as err:
        print(f"FAIL {root.name}/families: {type(err).__name__}: {err}")
        return 1
    index = root / "admission" / "families" / "cases.json"
    if not index.exists():
        print(f"FAIL {root.name}: no {index} (run emit_fixtures)")
        return 1
    _, carts, _, _ = loader.read_dir(root)
    failures = 0
    for c in json.loads(index.read_text())["cases"]:
        d = interp.Decider(cart.MatrixStore(carts.items()))
        sub = index.parent
        try:
            d.admit_family((sub / c["manifest"]).read_bytes(), [(sub / a).read_bytes() for a in c["artifacts"]])
            print(f"FAIL {root.name}/families/{c['name']}: admitted, want {c['rule']}")
            failures += 1
        except (family.ManifestError, interp.FamilyError) as err:
            if err.rule == c["rule"]:
                print(f"ok   {root.name}/families/{c['name']}: {c['rule']}")
            else:
                print(f"FAIL {root.name}/families/{c['name']}: {err.rule} ({err}), want {c['rule']}")
                failures += 1
    return failures


def proof_dir(root):
    """One directory's proof files: returns the failure count."""
    index = root / "proofs.json"
    if not index.exists():
        print(f"FAIL {root.name}: no {index} (run emit_fixtures)")
        return 1
    failures = 0
    for e in json.loads(index.read_text())["proofs"]:
        name = e["name"]
        art_bytes = (root / e["artifact"]).read_bytes()
        art = artifact.decode(art_bytes)
        assert art.hash == bytes.fromhex(e["hash"]), "H(A) mismatch"
        if name in ARTIFACT_KATS:
            got = hashlib.sha3_256(art_bytes).hexdigest()
            if got != ARTIFACT_KATS[name]:
                print(f"FAIL {name}/artifact-kat: SHA3-256 {got}, pinned {ARTIFACT_KATS[name]}")
                failures += 1
            else:
                print(f"ok   {name}/artifact-kat: {art.mode.magic.decode()}, SHA3-256 {got[:16]}...")
        if not isinstance(art, artifact.LevelArtifact) or art.level.opening != artifact.Opening(**e["opening"]):
            print(f"FAIL {name}/level: the artifact's opening record is not the index's")
            failures += 1
            continue
        lv = art.level
        print(f"ok   {name}/level: {art.mode}, arity {lv.arity}, {lv.opening}")
        cases = pads_level_cases(art_bytes)
        for case, mutated, rule in cases:
            try:
                artifact.decode(mutated)
                print(f"FAIL {name}/{case}: accepted, want {rule}")
                failures += 1
            except artifact.ArtifactError as err:
                if err.rule == rule:
                    print(f"ok   {name}/{case}: {rule}")
                else:
                    print(f"FAIL {name}/{case}: {err.rule} ({err}), want {rule}")
                    failures += 1
        data = (root / e["proof"]).read_bytes()
        if len(data) != e["bytes"]:
            print(f"FAIL {name}: {len(data)} bytes, the index says {e['bytes']}")
            failures += 1
            continue
        if name in PROOF_FILE_KATS:
            got = hashlib.sha3_256(data).hexdigest()
            if got != PROOF_FILE_KATS[name]:
                print(f"FAIL {name}/kat: SHA3-256 {got}, pinned {PROOF_FILE_KATS[name]}")
                failures += 1
            else:
                print(f"ok   {name}/kat: SHA3-256 {got[:16]}...")
        pf = proof.decode(data, art)
        header = proof.Header(art.hash, bytes.fromhex(e["public"]), e["label"].encode())
        if pf.header != header:
            print(f"FAIL {name}: the header is not the run the index names")
            failures += 1
        if proof.encode(pf, art) != data:
            print(f"FAIL {name}: encode(decode(b)) != b")
            failures += 1
        else:
            print(f"ok   {name}/round-trip: {len(data)} bytes, {len(pf.reads)} reads, {len(pf.columns)} columns")
        try:
            positions = proof.verify_transcript(data, art, int(e["after"], 16))
            if positions != e["positions"]:
                print(f"FAIL {name}/verify: positions diverge from the Rust verifier's")
                failures += 1
            else:
                print(f"ok   {name}/verify: accept, after and {len(positions)} Merkle paths agree")
        except (proof.FileError, interp.Reject) as err:
            print(f"FAIL {name}/verify: {type(err).__name__}: {err}")
            failures += 1
        for case, thunk, want, what in proof_cases(data, art, e["positions"], int(e["after"], 16)):
            got = _refused(thunk, want, what)
            if got is None:
                print(f"ok   {name}/{case}: {want.__name__}")
            else:
                print(f"FAIL {name}/{case}: {got}")
                failures += 1
    return failures


def main():
    math = "pure python"
    if "--math" in sys.argv:
        which = sys.argv[sys.argv.index("--math") + 1]
        assert which == "galois", which
        math = f128.use_galois()
    print(f"math backend: {math}")
    path = FIXTURES / "fixtures.json"
    fx = json.loads(path.read_text())
    failures = 0

    for a, b, c in fx["mul_kats"]:
        got = f128.mul(int(a, 16), int(b, 16))
        if got != int(c, 16):
            print(f"FAIL mul kat: {a} * {b} = {got:032x}, want {c}")
            failures += 1
    print(f"mul kats: {len(fx['mul_kats'])} checked")

    for fa in fx["artifacts"]:
        data = bytes.fromhex(fa["bytes"])
        art = artifact.decode(data)
        if "hash" in fa:
            assert art.hash == bytes.fromhex(fa["hash"]), "H(A) mismatch"
        label = fa["label"].encode()
        leaf_spec = fa["leaves"]
        for case in fa["cases"]:
            # The inputs Rust's run took: the public item, which the
            # interpreter requires them to be.
            inputs = [int(v, 16) for v in case["inputs"]]
            reads = [(tag, [int(v, 16) for v in vals]) for tag, vals in case["reads"]]
            replay = interp.ListReplay(reads, trailing=case["trailing"])
            transcript = Transcript.keyed(label, art.hash)
            try:
                outputs = interp.run(art, leaves.leaves_for(leaf_spec), inputs, transcript, replay)
                verdict = "accept"
            except interp.Reject as e:
                outputs, verdict = None, "reject"
                reason = str(e)
            name = f"{fa['name']}/{case['name']}"
            if verdict != case["expect"]:
                extra = f" ({reason})" if verdict == "reject" else ""
                print(f"FAIL {name}: {verdict}{extra}, want {case['expect']}")
                failures += 1
                continue
            if verdict == "accept":
                want = [int(v, 16) for v in case["outputs"]]
                if outputs != want:
                    print(f"FAIL {name}: outputs diverge")
                    failures += 1
                    continue
            print(f"ok   {name}: {verdict}")

        if art.checks or art.relations:
            # Python-only: omitting the key is an error, never a pass. (A
            # tape that states no relation decides nothing, so it has no
            # verdict to lose; the retired merge's was the one such tape.)
            case0 = fa["cases"][0]
            reads = [(tag, [int(v, 16) for v in vals]) for tag, vals in case0["reads"]]
            unkeyed = Transcript(label)
            try:
                interp.run(
                    art,
                    leaves.leaves_for(leaf_spec),
                    interp.public_inputs(art, unkeyed),
                    unkeyed,
                    interp.ListReplay(reads, trailing=case0["trailing"]),
                )
                print(f"FAIL {fa['name']}/no-key: accepted without the verifier key")
                failures += 1
            except interp.Reject:
                print(f"ok   {fa['name']}/no-key: reject")

        # Python-only: inputs other than the public item are refused --
        # one more than the tape reads, or its first moved.
        case0 = fa["cases"][0]
        reads = [(tag, [int(v, 16) for v in vals]) for tag, vals in case0["reads"]]
        keyed = Transcript.keyed(label, art.hash)
        right = interp.public_inputs(art, keyed)
        wrong = [right + [right[0] if right else 1]]
        if right:
            wrong.append([right[0] ^ 1] + right[1:])
        for i, inputs in enumerate(wrong):
            try:
                interp.run(
                    art,
                    leaves.leaves_for(leaf_spec),
                    inputs,
                    Transcript.keyed(label, art.hash),
                    interp.ListReplay(reads, trailing=case0["trailing"]),
                )
                print(f"FAIL {fa['name']}/wrong-inputs-{i}: accepted inputs other than the public item")
                failures += 1
            except interp.Reject:
                print(f"ok   {fa['name']}/wrong-inputs-{i}: reject")

    failures += proof_files()

    if failures:
        print(f"\n{failures} FAILURES")
        sys.exit(1)
    print("\nall fixtures agree with the Rust interpreter and the Rust proof files")


if __name__ == "__main__":
    main()
