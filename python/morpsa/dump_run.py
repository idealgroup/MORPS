"""What accept_check reads of a proof: its label and public item, its reads,
and each matrix call's inputs and outputs as this decider computed them.

    python3 -m morpsa.dump_run FILES_DIR PROOF LABEL_HEX OUT
"""

import sys

from . import artifact, interp, loader, proof


class Recording:
    """A leaf that keeps what it answered."""

    def __init__(self, inner, index, log):
        self.inner, self.index, self.log = inner, index, log
        self.id, self.param = getattr(inner, "id", None), getattr(inner, "param", None)

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def eval(self, ins):
        out = self.inner.eval(ins)
        self.log.append((self.index, list(ins), list(out)))
        return out


def dump(files_dir, proof_path, label_hex, out_path):
    from .sponge import Transcript

    decider, _ = loader.decider_for(files_dir)
    with open(proof_path, "rb") as f:
        data = f.read()
    art = decider.levels[bytes(data[8:40])]
    pf = proof.decode(data, art)
    public = bytes(pf.header.public)
    reads = pf.reads[:-1]
    ubar = [v for t, vals in reads if t == artifact.TAG_UBAR for v in vals]
    log = []
    answers = decider._answers(art, ubar)
    leaves = [Recording(leaf, i, log) if art.calls[i][4] is not None else leaf for i, leaf in enumerate(answers)]
    transcript = Transcript.keyed(bytes.fromhex(label_hex), public)
    interp._walk(art, leaves, interp.public_inputs(art, transcript), transcript, interp.ListReplay(reads))
    with open(out_path, "w") as f:
        f.write(f"{label_hex} {public.hex()}\n")
        for tag, vals in pf.reads:
            f.write(f"read {tag}|{' '.join(map(str, vals))}\n")
        for k, ins, outs in log:
            f.write(f"call {k}|{' '.join(map(str, ins))}|{' '.join(map(str, outs))}\n")
        for salt, payload in pf.columns:
            f.write(f"column {bytes(salt).hex() or '-'} {bytes(payload).hex()}\n")
        for sib in pf.siblings:
            f.write(f"sibling {bytes(sib).hex()}\n")


if __name__ == "__main__":
    dump(*sys.argv[1:5])
