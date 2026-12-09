"""morpsa: the MORPS verifier-artifact interpreter in Python.

Every hash is stock SHA3-256 (hashlib): a challenge is half of SHA3-256
of the framed transcript (sponge.Transcript, docs/hash-function.md
section 4), and the artifact's hash, the verifier key the transcript
absorbs after its label, is that transcript's first squeeze under its
own label. No Keccak permutation is implemented here. Deciding a
level: interp.Decider (python/README.md).

    from morpsa import verify
    outputs = verify(artifact_bytes, leaves, reads, label=b"...")

raises interp.Reject on any failure; on acceptance returns the
artifact's declared outputs.
"""

from . import artifact as _artifact
from . import interp as _interp
from .sponge import Transcript


def verify(artifact_bytes, leaves, reads, *, label, trailing=False):
    """Decode, validate, and interpret one proof against one artifact.
    The transcript absorbs the
    label and then the verifier key -- the hash of the loaded bytes --
    before the first event, per docs/verifier-artifact-format.md
    section 9; the tape's inputs are that public item's elements
    (interp.public_inputs), so the caller supplies none."""
    art = _artifact.decode(artifact_bytes)
    transcript = Transcript.keyed(label, art.hash)
    replay = _interp.ListReplay(reads, trailing=trailing)
    return _interp.run(art, leaves, _interp.public_inputs(art, transcript), transcript, replay)
