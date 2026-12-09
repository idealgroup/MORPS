# Refactoring: how a cleanup pass is run

**Status:** working method. The rules it applies are
[`AGENTS.md`](../AGENTS.md); the mechanics are
[`CONTRIBUTING.md`](../CONTRIBUTING.md). This file is the order of work
and the things that went wrong once.

## 1. The goal, stated so it can be checked

A refactor reduces lines without changing behaviour. "Behaviour" is
measured, not argued: no proof byte, key, artifact hash, CART hash or
fixture byte moves; no prover time, memory, proof size or parent gate
count regresses. A PR that cannot show both by the pins and a
measurement is not a refactor and is reviewed as a change.

Three standards decide what to change:

- the same thing written twice is one thing;
- a flat array indexed with layout arithmetic is a type (index
  arithmetic lives in the type or at a serialization boundary; code
  elsewhere iterates or names a field; hot loops may stay flat with the
  layout computed once);
- an abstraction that exists is used, not worked around.

## 2. Order of work

1. **Survey first, read-only, in parallel.** One agent per crate group,
   one for dead code across the workspace, one for docs against code,
   and one per AGENTS.md section group. Each writes findings with
   `file:line`, an honest line estimate, a risk note (pin? hot path?),
   and a confidence. No cargo in a survey: builds collide.
2. **Map the collisions before building.** List every open branch and
   the files it rewrites (`git diff --numstat base...branch`). A
   refactor in a file another branch rewrites is wasted or lost. Defer
   it, say so, and come back after that branch lands.
3. **Design before the type-level work.** Replacing indexed arrays with
   types is a design (AGENTS.md §9): write it, with each type's API, the
   sites it removes, the net lines and the hot-path handling, and have
   it agreed. Pure deletion needs no design.
4. **Build in small PRs, one concern each**, three builders at a time at
   most (§5), each in its own worktree, each gated in full before it is
   opened.
5. **Merge in dependency order, rebasing and re-gating each PR on the
   master of the moment** (§6). Then run the full gate on the merged
   master once.
6. **Record the leftovers**: what was deferred and why, what moves a pin
   and so waits for the owner, what was discarded. The next pass starts
   from that list.

## 3. What a cleanup PR must show

- The finding it answers and every site it moved; every site it left,
  with the reason.
- Net lines, honestly. A new type is counted with its docs and tests. A
  type larger than the sites it replaces is not a win; say so and let
  the owner choose. Naming-only changes are called naming-only.
- The gate: the fast tier, the slow binaries, the fast tier under
  `check-asserts`, the rustdoc gate, the clippy count against the
  current ceiling. A pin that moves means the change is wrong, not that
  the pin needs updating; never run with `UPDATE_EXPECT` in a refactor.
- Where an emitter or a mirror is touched: the fixtures regenerated and
  diffed byte for byte, the Python KATs and `test_decider`.
- Where a hot path is touched: the named bench or the S₂ prover time,
  single thread, same seed, several runs interleaved with the base,
  with the machine load stated. Wall time under load is noise; report
  CPU time.
- Where verifier arithmetic is touched: `morps_core::audit` on every
  recorded tape before and after, expected identical.

## 4. Lessons, each learned once

- **Accessors do not shrink code.** Wrapping `base + j*w + h` in a
  method is line-for-line neutral plus the type. The gain is when the
  abstraction removes the access: iterate instead of index, make the
  walker return the structured point it already knows, hold one
  canonical representation and convert only at the boundaries.
- **A type added before its sites are free is debt.** On a master whose
  sites sit in files another branch rewrites, the type lands and the
  deletions do not. Wait, or land the type together with its deletions.
- **Surveys estimate; builders measure.** Survey line counts ran two to
  three times short for types and long for deletions blocked elsewhere.
  Report the built number.
- **`cargo fmt --all` is not run.** Master does not pass `fmt --check`;
  a format pass drags hundreds of files into a PR.
- **A rebase is not a merge check.** GitHub's "mergeable" is textual. A
  PR based on a master older than a big merge is rebased and re-gated
  before it is merged, whatever the flag says. A merge script reads the
  gate's exit status before it merges.
- **Retarget a stacked child before deleting its base.** Merging a base
  PR with branch deletion closes its stacked child, and a closed PR's
  base cannot be changed. The commits survive at `refs/pull/N/head`.
- **Shell quoting in refspecs.** In zsh `$br:refs/...` reads `:r` as a
  modifier; write `${br}:refs/...`.
- **Three builders, cargo one at a time.** Six concurrent workspace
  gates exhausted 64 GB of memory and a 10-core load of 265. Each agent
  runs one cargo invocation at a time; three agents build at once.
- **A separate target dir for a base-vs-branch comparison.** Cargo
  hashes path crates relative to the workspace root; a second checkout
  built into the same `CARGO_TARGET_DIR` lets stale artifacts count as
  fresh.
- **Delete, do not rename, and do not add a helper for two copies.** A
  shared helper replaces three or more copies, or it is not written.
- **The mirrors are part of the change.** A format rule the doc states
  and no decoder enforces is a bug in Rust and Python at once;
  fix both with one KAT.

## 5. Running agents

- Surveys are read-only and cheap; run them widely.
- Builders get a brief with: the finding, the files they own, the files
  they must not touch and why, the gate, the measurement, and the
  report format (PR URL, sites taken and left, net lines, every gate
  result verbatim, "not checked"). A builder that finds the survey
  wrong says so and follows the code.
- Everything an agent needs is in files it can read, not in the
  conversation; the design and the findings are written to disk first.

## 6. Merging a batch

For PRs in dependency order: fetch, rebase the branch onto the current
master, resolve keeping master's newer code and the PR's intent, run the
full gate, force-push with lease, merge, then `cargo check` the new
master before the next one. Stop at the first failure and report it;
never narrow a gate to pass it. After the batch, one full gate on master.
