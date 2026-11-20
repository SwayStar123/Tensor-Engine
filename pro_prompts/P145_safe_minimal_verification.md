# P145 — Provably safe minimal verification per change and per merge train

You are a senior engineer and research mathematician with read access to the Tensor Engine repository (current directory). Read CLAUDE.md first; it is binding.

- Do not run tests, builds, Lean, derivations or training: this PC is memory-limited. Read the code, git history, `tests/file_times.json`, `tests/file_memory.json`, the goldens and the docs.
- Write the complete answer in your reply.
- Label claims **proved**, **measured from repo data** or **heuristic**.
- The answer must be directly actionable: give file:line-level changes, the exact tests that would show they are correct, and an estimate of the effect in hours or GB saved, or coefficients changed.
- Never propose loosening a test, a tolerance or a check: cut cost only by principled means (CLAUDE.md "Attack the bottleneck").

## Context
- The fast tier is about 22,800 tests and takes 1.5–2 h on a 4-core VM. Merge trains (several squash-merged PRs) need the full suite. Master hasn't moved in 25 h because verification is the bottleneck.
- There is change-aware selection on PR #293 (`tools/affected_tests.py`, branch `claude/change-aware-test-selection-p2jxwx`), and memory-aware scheduling on PRs #342–#346.
- The derivation goldens (`tests/golden/derivation/`, `tools/behaviour_dump.py`) already capture most engine behaviour.

## Targets
1. A selection rule that is sound: a test is skipped only when a proof shows its outcome cannot change. Candidates:
   - import / dependency closure at function level;
   - golden-diff equivalence (if a change leaves every derivation golden byte-identical, which tests are implied?);
   - Lean dependency closure (`tools/lean_import_graph.py`).
   State the soundness argument and where it can fail (dynamic dispatch, registries, monkeypatching, generated files).
2. For a merge train of k PRs, the minimal verified set: the union rule, plus what must be re-run on the merged head because of semantic interaction (overlap since the base).
3. The slowest 50 test files: which are slow because they re-derive the same graphs, and how to share or cache derivations soundly, keyed on the content hash of the engine code they read.
4. A concrete plan with the expected wall-clock for a typical train.
