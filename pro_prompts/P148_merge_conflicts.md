# P148 — Semantic merge conflicts between parallel engine PRs

You are a senior engineer and research mathematician with read access to the Tensor Engine repository (current directory). Read CLAUDE.md first; it is binding.

- Do not run tests, builds, Lean, derivations or training: this PC is memory-limited. Read the code, git history, `tests/file_times.json`, `tests/file_memory.json`, the goldens and the docs.
- Write the complete answer in your reply.
- Label claims **proved**, **measured from repo data** or **heuristic**.
- The answer must be directly actionable: give file:line-level changes, the exact tests that would show they are correct, and an estimate of the effect in hours or GB saved, or coefficients changed.
- Never propose loosening a test, a tolerance or a check: cut cost only by principled means (CLAUDE.md "Attack the bottleneck").

## Context
Many leads branch from different bases and collide semantically, not textually. Recent cases:
- #350 against #287: two readings of early-entry gradients;
- #353 against #325: each fixes the same over-read from a different side, and together they under-read by G^½, which is unsound;
- #334 against #340: an optimizer change silently broke another PR's expected slice reading.

Each conflict costs a review and fix round. Generated files (goldens, `Rules/Gen.lean`, claims) conflict mechanically on every train.

## Targets
1. A mechanical detector for semantic conflicts, run before squash-merging, for example:
   - golden-diff algebra: the combined diff is not the union of the individual diffs;
   - a per-claim or per-rule ownership map;
   - re-deriving only the graphs whose touched rules overlap.
   State what it can and cannot catch.
2. How to make generated files conflict-free: regenerate after merge, never merge them, with a check.
3. A branching and stacking discipline for leads that minimises these conflicts without serialising all work.
4. Concrete tooling changes (file:line), and the expected time saved per train.
