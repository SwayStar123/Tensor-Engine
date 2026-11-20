# P146 — Exact algorithmic speedups for the derivation solver

You are a senior engineer and research mathematician with read access to the Tensor Engine repository (current directory). Read CLAUDE.md first; it is binding.

- Do not run tests, builds, Lean, derivations or training: this PC is memory-limited. Read the code, git history, `tests/file_times.json`, `tests/file_memory.json`, the goldens and the docs.
- Write the complete answer in your reply.
- Label claims **proved**, **measured from repo data** or **heuristic**.
- The answer must be directly actionable: give file:line-level changes, the exact tests that would show they are correct, and an estimate of the effect in hours or GB saved, or coefficients changed.
- Never propose loosening a test, a tolerance or a check: cut cost only by principled means (CLAUDE.md "Attack the bottleneck").

## Context
- Derivations of large replicas take 10–70 min (DeepSeek V4.1 four-axis: 680–795 s; three-axis over 40–70 min; the head-wise case was 110 min before PR #353).
- A profile of the head-wise case (PR #353's report, via `gh pr view 353`) found the time in `derive_propagation` → `built_parts` → `_sweep_changes` → `fixpoint._Cells._split`: a cell split 30–55 levels deep, doing exact LP feasibility checks.
- Other known costs:
  - whole `_derive_with` reruns on `_UnverifiedInits`;
  - no reuse across share iterations (memos keyed on the assumptions token, `solve.py:1775`);
  - `_couplings` sampling grids (65 rays × 9 solves per 4-axis component).
- Code: `tensor_engine/solve.py`, `fixpoint.py`, `exponents.py`, `parametric*.py`, `provenance.py`.

## Targets
1. Identify the top cost centres from the code structure and the profile evidence, and estimate the counts for the V4.1 replica.
2. For each, an exact speedup (no cap, no tolerance): incremental or warm-started LPs, memoisation by canonical form, symmetry reduction (identical heads, experts and layers solved once per orbit), cell-split pruning by LP duality certificates, and reuse across share iterations keyed on the shares actually read.
3. A soundness argument that each one leaves every derivation golden byte-identical, and the test that shows it.
4. An implementation order by expected saving.
