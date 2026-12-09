"""The two-decider agreement (python/README.md).

    python3 -m morpsa.agree [--jobs N] [--files DIR] <shape dir> ...

A shape directory is emit_decider_proofs's: index.tsv, the proofs, and (unless
--files points elsewhere) the artifact and CART files. The
second decider decides every proof and writes one TSV line per proof to the
shape's agree.tsv; the exit status is 0 when every verdict and every refusal's
kind (`kind_of`) equals index.tsv's and the honest proof ends on index.tsv's
`after`. A refusal of a tampered proof as Setup, on either side, is a failure:
a proof is never the decider's own inputs disagreeing.

Multiprocess because a decide is pure Python; the verdict of each proof is a
function of its bytes and the files alone (the workers share nothing).
"""

import argparse
import multiprocessing
import os
import sys
import time

from . import interp, loader, query
from .cart import CartError
from .artifact import ArtifactError
from .proof import FileError

_DECIDER = None
_ARGS = None


def _init(files_dir, label, state):
    global _DECIDER, _ARGS
    _DECIDER, _ = loader.decider_for(files_dir)
    # The role the honest proof's header names, as emit_decider_proofs'
    # decide_verdicts takes it: a tampered header's is not the caller's.
    with open(os.path.join(files_dir, "honest.morpsp"), "rb") as f:
        role = _DECIDER.role_of(f.read())
    _ARGS = (label, state, role)


def kind_of(e):
    """A refusal's kind, the label emit_decider_proofs' `kind` gives Rust's:
    the layer that said no. Classification past the layer is not part of the
    contract (docs/verifier-artifact-format.md section 9)."""
    if isinstance(e, FileError):
        return "file"
    if isinstance(e, (interp.Setup, CartError, ArtifactError)):
        return f"setup:{e}"
    if isinstance(e, interp.OpeningReject):
        return "reject:opening"
    if isinstance(e, query.QueryReject):
        return f"reject:{e.at}"
    named = {
        interp.UnknownArtifact: "unknown-artifact",
        interp.KeyMismatch: "key",
        interp.NotInFamily: "not-in-family",
        interp.RoleMismatch: "role",
        interp.LabelMismatch: "label",
        interp.StateMismatch: "state",
    }
    for cls, k in named.items():
        if isinstance(e, cls):
            return k
    return "stream"


def verdict(args):
    """(file, verdict, kind, the refusal's class name, CPU seconds, after hex).
    The CPU time is this process's, so it does not count the machine's other
    load."""
    dir_, name = args
    with open(os.path.join(dir_, name), "rb") as f:
        data = f.read()
    t0 = time.process_time()
    label, (dk, k), role = _ARGS
    try:
        decided = _DECIDER.decide(data, label, role, dk, k)
    except (interp.Reject, FileError, CartError, ArtifactError) as e:
        cls = f"{type(e).__name__}:{e.at}" if isinstance(e, query.QueryReject) else type(e).__name__
        return name, "reject", kind_of(e), cls, time.process_time() - t0, ""
    return name, "accept", "", "", time.process_time() - t0, f"{decided.transcript.challenge():032x}"


def read_index(dir_):
    with open(os.path.join(dir_, "index.tsv")) as f:
        lines = f.read().splitlines()
    head = lines[0].split("\t")
    label, state = bytes.fromhex(head[1]), (head[3], head[4])
    after = head[6]
    rows = [line.split("\t") for line in lines[1:]]
    return label, state, after, rows


def decide_shape(dir_, files_dir, jobs):
    label, state, after, rows = read_index(dir_)
    names = [r[0] for r in rows]
    t0 = time.perf_counter()
    if jobs > 1 and len(names) > 4:
        with multiprocessing.Pool(jobs, initializer=_init, initargs=(files_dir, label, state)) as pool:
            got = pool.map(verdict, [(dir_, n) for n in names], chunksize=1)
    else:
        _init(files_dir, label, state)
        got = [verdict((dir_, n)) for n in names]
    return label, state, after, rows, got, time.perf_counter() - t0


def agree_dir(dir_, files_dir, jobs):
    """(agreement record, per-file results); see `report`."""
    label, state, after, rows, got, elapsed = decide_shape(dir_, files_dir, jobs)
    by_name = {g[0]: g[1:] for g in got}
    disagree, wrong_after, setups = [], [], []
    honest_times, refused, accepted = [], 0, 0
    for name, group, rust, rust_kind in rows:
        v, kind, cls, s, a = by_name[name]
        if v != rust or kind != rust_kind:
            disagree.append((name, group, rust, rust_kind, v, kind, cls))
        if group != "honest" and (kind.startswith("setup") or rust_kind.startswith("setup")):
            setups.append((name, group, rust_kind, kind))
        if group == "honest":
            honest_times.append(s)
            if v == "accept" and a != after:
                wrong_after.append((name, a, after))
        if v == "accept":
            accepted += 1
        else:
            refused += 1
    return {
        "dir": dir_, "n": len(rows), "accepted": accepted, "refused": refused,
        "disagree": disagree, "wrong_after": wrong_after, "setups": setups,
        "fold_lies": {r[0] for r in rows if r[1] == "fold-lie"},
        "honest_s": max(honest_times) if honest_times else 0.0, "elapsed_s": elapsed,
    }, got


def write_tsv(dir_, got):
    with open(os.path.join(dir_, "agree.tsv"), "w") as f:
        for name, v, kind, cls, s, a in got:
            f.write(f"{name}\t{v}\t{kind}\t{cls}\t{s:.3f}\t{a}\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--files", help="a directory of artifact and CART files to decide under")
    ap.add_argument("dirs", nargs="+")
    a = ap.parse_args(argv)
    ok = True
    for d in a.dirs:
        files = a.files or d
        rec, got = agree_dir(d, files, a.jobs)
        write_tsv(d, got)
        good = not rec["disagree"] and not rec["wrong_after"] and not rec["setups"]
        ok = ok and good
        print(f"{os.path.basename(d.rstrip('/')):14} {rec['n']:5} proofs, {rec['accepted']} accepted, {rec['refused']} refused, "
              f"{len(rec['disagree'])} disagree; honest {rec['honest_s']:.1f} s CPU, {rec['elapsed_s']:.0f} s wall in all"
              + ("" if good else f"\n  disagreements: {rec['disagree'][:5]} {rec['wrong_after']} {rec['setups'][:5]}"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
