"""A family's manifest, MORPSF01, and its key (docs/family-key.md
sections 2 and 3; morps_artifact::family): each role's artifact hash in
role order, at least one and none twice. The key is the fresh-sponge hash
of the manifest's bytes under domain 0x15, a family of one role's included."""

from .sponge import FAMILY, fresh_hash

MAGIC = b"MORPSF01"
EXT = ".morpsf"


class ManifestError(Exception):
    """A manifest refused, by its rule: "F1" (the bytes) or "F2" (a hash
    twice)."""

    def __init__(self, msg, rule):
        super().__init__(f"manifest, {rule}: {msg}")
        self.rule = rule


def decode(data: bytes):
    """The roles' artifact hashes, in role order."""
    if data[:8] != MAGIC:
        raise ManifestError("not a MORPSF01 manifest", "F1")
    if len(data) < 12:
        raise ManifestError("cut inside the count", "F1")
    n = int.from_bytes(data[8:12], "little")
    if n == 0:
        raise ManifestError("no role", "F1")
    if len(data) - 12 != 32 * n:
        raise ManifestError(f"{len(data) - 12} bytes after a count of {n}, not {32 * n}", "F1")
    hashes = [bytes(data[12 + 32 * r : 44 + 32 * r]) for r in range(n)]
    for j, h in enumerate(hashes):
        if h in hashes[:j]:
            raise ManifestError(f"roles {hashes.index(h)} and {j} are one artifact", "F2")
    return hashes


def encode(hashes) -> bytes:
    return MAGIC + len(hashes).to_bytes(4, "little") + b"".join(hashes)


def key(data: bytes) -> bytes:
    """The family key of a manifest's bytes (morps_artifact::family::Manifest::key)."""
    decode(data)
    return fresh_hash(FAMILY, data)


def file_name(k: bytes) -> str:
    """The name a manifest is stored under: its key in hex, then .morpsf."""
    return k.hex() + EXT
