#!/usr/bin/env python3
"""The docs guard (CONTRIBUTING.md, "The gate", step 0): checks that the
docs and comments still name what the code has.

1. Every relative Markdown link resolves to a file.
2. Every format magic written in a doc, README or Rust comment is the
   code's current one.
3. Every backticked workspace path (`morps-*/...`, `docs/...`,
   `python/...`, `scripts/...`) exists.

    python3 scripts/docs-guard.py

Exits 1 and lists each finding on a failure. Standard library only.
"""

import itertools
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SKIP_DIRS = {"target", ".git", "lean", "node_modules", ".claude"}
# Written by the emitters, not checked in.
GENERATED = ("python/fixtures",)

MAGIC_SOURCES = {
    "morps-core/src/artifact.rs": r'pub const (?:CLEAR_)?MAGIC: \[u8; 8\] = \*b"(MORPS\w{3})"',
    "morps-artifact/src/file.rs": r'pub const MAGIC: \[u8; 8\] = \*b"(MORPS\w{3})"',
    "morps-snark/src/recursion/prover_key.rs": r'const MAGIC: &\[u8; 8\] = b"(MORPS\w{3})"',
    "morps-snark/src/recursion/cache.rs": r'DIRECTORY_MAGIC: &\[u8; 8\] = b"(MORPS\w{3})"',
}
MAGIC = re.compile(r"MORPS[ACKPD][0-9]{2}")
LINK = re.compile(r"\]\(([^)\s]+)\)")
PATH = re.compile(r"`((?:morps(?:-[a-z]+)?|docs|python|scripts)/[^`\s]*)`")


def files(suffixes):
    """The tracked files with these suffixes, outside SKIP_DIRS."""
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    for rel in out.splitlines():
        if rel.split("/")[0] in SKIP_DIRS or pathlib.PurePath(rel).suffix not in suffixes:
            continue
        yield rel, ROOT / rel


def retired_magics():
    """The retired artifact magics (`morps_core::artifact`): named only by the format's own doc."""
    src = (ROOT / "morps-core/src/artifact.rs").read_text()
    body = re.search(r"const RETIRED: [^=]*= \[(.*?)\];", src, re.S).group(1)
    return set(re.findall(r'b"(MORPS\w{3})"', body))


def current_magics():
    found = set()
    for rel, pat in MAGIC_SOURCES.items():
        hits = re.findall(pat, (ROOT / rel).read_text())
        if not hits:
            sys.exit(f"docs-guard: no magic found in {rel}; update MAGIC_SOURCES")
        found.update(hits)
    return found


def expand(path):
    """`a/{b, c}.rs` -> a/b.rs, a/c.rs (one brace group per segment)."""
    parts = re.split(r"(\{[^}]*\})", path)
    choices = [[c.strip() for c in p[1:-1].split(",")] if p.startswith("{") else [p] for p in parts]
    return ["".join(c) for c in itertools.product(*choices)]


def path_exists(path):
    path = re.sub(r":[0-9][0-9,\-–]*$", "", path).rstrip(".,;")
    if any(ch in path for ch in "*<>…") or "::" in path or path.startswith(GENERATED):
        return True
    return all((ROOT / p).exists() for p in expand(path) if p)


def main():
    magics = current_magics()
    retired = retired_magics()
    bad = []
    for rel, p in files({".md"}):
        for n, line in enumerate(p.read_text().splitlines(), 1):
            for target in [] if "$$" in line else LINK.findall(line):
                if re.match(r"[a-z]+:", target) or target.startswith("#"):
                    continue
                dest = (p.parent / target.split("#")[0]).resolve()
                if not dest.exists():
                    bad.append(f"{rel}:{n}: broken link {target}")
            for m in MAGIC.findall(line):
                if m not in magics and not (m in retired and rel == "docs/verifier-artifact-format.md"):
                    bad.append(f"{rel}:{n}: magic {m} is not current ({', '.join(sorted(magics))})")
            for path in PATH.findall(line):
                if not path_exists(path):
                    bad.append(f"{rel}:{n}: no such path `{path}`")
    for rel, p in files({".rs"}):
        for n, line in enumerate(p.read_text().splitlines(), 1):
            if not line.lstrip().startswith("//"):
                continue
            for m in MAGIC.findall(line):
                if m not in magics:
                    bad.append(f"{rel}:{n}: magic {m} in a comment is not current")
    for b in bad:
        print(b)
    print(f"docs-guard: {len(bad)} finding(s)", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
