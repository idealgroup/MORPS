"""The decider's loader: the one module that reads files. It hands bytes to
the pure deciders (interp.Decider, cart.MatrixStore); nothing it reads is
trusted past the hashes those deciders check."""

import os

from . import artifact, cart, family, interp


def read_dir(path):
    """(artifacts, carts, proofs, manifests): name -> bytes for each file of
    a directory, by extension (.morpsa, .cart, .morpsp, .morpsf)."""
    artifacts, carts, proofs, manifests = {}, {}, {}, {}
    for name in sorted(os.listdir(path)):
        p = os.path.join(path, name)
        if not os.path.isfile(p):
            continue
        with open(p, "rb") as f:
            data = f.read()
        if name.endswith(".morpsa"):
            artifacts[name] = data
        elif name.endswith(".cart"):
            carts[name] = data
        elif name.endswith(".morpsp"):
            proofs[name] = data
        elif name.endswith(family.EXT):
            manifests[name] = data
    return artifacts, carts, proofs, manifests


def admit_dir(d, artifacts, manifests):
    """Every family of a directory admitted (morps_decider::Decider::admit_dir):
    each manifest under its key (F3), each artifact under its hash and some
    manifest's; returns the keys."""
    for name, b in artifacts.items():
        if name != artifact.hash_bytes(b).hex() + ".morpsa":
            raise interp.FamilyError(f"{name} is stored under another name than its hash", "BadName")
    keys, named = [], set()
    for name, m in sorted(manifests.items()):
        k = family.key(m)
        if name != family.file_name(k):
            raise interp.FamilyError(f"{name} is stored under another name than its key", "BadName")
        roles = family.decode(m)
        named.update(roles)
        arts = []
        for r, h in enumerate(roles):
            if h.hex() + ".morpsa" not in artifacts:
                raise interp.FamilyError(f"role {r}: the directory lacks its artifact", "MissingRole")
            arts.append(artifacts[h.hex() + ".morpsa"])
        keys.append(d.admit_family(m, arts))
    for b in artifacts.values():
        if artifact.hash_bytes(b) not in named:
            raise interp.FamilyError("an artifact no manifest names", "NotInFamily")
    return keys


def decider_for(path):
    """A decider over a directory's CART files with its families admitted."""
    artifacts, carts, _, manifests = read_dir(path)
    store = cart.MatrixStore(carts.items())
    d = interp.Decider(store)
    return d, admit_dir(d, artifacts, manifests)
