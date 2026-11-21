# P235 — Stated sweep, batch 6: the delta-rule scan law (GDN / KDA hybrids)

You are a research mathematician with read access to the Tensor Engine repository (current directory, master at 9ca8e43e5). Read CLAUDE.md first; it is binding (theory-only engine: no fitted constants; constants come from closed forms or quadrature over the declared input law; checks on the user's module are allowed, fits are not).

- Do not run tests, builds, Lean, lake, derivations or training. Tiny numpy/sympy checks of a formula are fine (small torch CPU probes ≤ 1024 wide, ≤ 1 min, if indispensable). Edit no file; never check out a branch (read branches with `git show <rev>:<path>`).
- Write the complete answer in your reply. Put your exact model name and id on its first line. Never kill or stop a process you did not start.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem and rule, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces, at file:line, and what the engine would compute (inputs it reads, output it reports, refusal conditions).
- The givens are refereed; take them as given and do not re-derive them. Answers are under `results/pro_answers/`, referee reports under `results/pro_answers/verify/`, blind cross-checks under `results/blind/`.
- Proofs should be detailed enough to formalise in Lean 4 + Mathlib: name the lemmas needed and the existing `formal/TensorEngine/` declarations each step reuses.

## Why this matters (stated-assumption sweep)
Every coefficient of a release model is charged with every `Stated` its derivation lists (`tensor_engine/verification.py` on
`origin/cl-verify-status`; `results/pro_answers/verify/P153.md` explains why no per-coefficient narrowing is proved yet), so the
release models read 0 proved / 0 derived coefficients (PR #368: Llama 273, GDN 420, KDA 441, V4.1 565 stated). A name moves off
"stated" only when it is (D) derived from graph structure, (P) proved under the engine's declared laws, or (C) replaced by a
condition the engine checks on the user's module or data (`tensor_engine/validate.py`, `assumptions.CHECKS`), with a negative
control on which the check refutes. Reach data: `results/sweeps/stated_rank.txt` (release coefficient reads, golden grid
sections). Per-name inventory (readers, existing checks, prior work, route guess): `results/sweeps/P201_stated_inventory.md`,
the blocks named below. P201 is an unrefereed extraction: re-check its file:line claims; the refereed reports it cites are the
givens.

## The names in this batch
- `independent scan inputs` (37), `effective memory` (38), `first-order change` (39), `uncorrelated scores` (40), `pooled gate
  energy` (41), `write/erasure path noncancellation` (42); also `attained divisors` (27) where it is the delta rule's.
- Reach: GDN and KDA release derivations (1 722 reads each), not on the grid.

## Givens and prior work
- P52-P54 (overlap, trained projection, rank-horizon), P128, P141, `verify/deltakernel.md`, `verify/delta2.md`, P79 / P85 (position-0
  row law), `docs/findings.md:83-96` (memory = min(sequence, decay horizon, erasure horizon ~ dk); fixed-rank keys' horizon r/h;
  trained memory read aligned only as an upper bound, P53); `tensor_engine/primitives/delta_rule.py:50-288`; todo O5 (scan
  inputs' per-position dependence +0.8% to +9% measured).

## Targets
1. **Second-moment recursion.** sol's batch target: a finite-memory conditional second-moment recursion for the executed
   GDN / KDA transition (`experiments/models/llama.py` `DeltaMixer`) with shared input and channel gates, including the key
   and β prediction-error gradients, that derives effective memory, first-order change and pooled gate energy instead of
   stating them.
2. **Independence and scores.** Independent scan inputs and uncorrelated scores: derive the per-position dependence from the
   short convolution and the shared input (the measured +0.8% to +9%), or a check.
3. **Noncancellation** of the write and erasure paths: prove under the derived init or give the counterexample gate law.

Final targets for every name in the batch:
- **Verdict per name**: DERIVABLE / PROVABLE (theorem + hypotheses the engine can certify) / CHECKABLE (the exact test on the
  user's module or data, its null, its negative control) / STAYS STATED (why, with the counterexample showing no structural
  answer exists). A partial result names the sub-case it settles (e.g. init only, one primitive family) and what the engine
  should then state for the rest.
- **Engine change** per settled name: file:line, what replaces the `Stated` (a `Decided`, a claim, a check in validate.py),
  which derivations stop listing it (count on the release renderings `results/pro_answers/P156-engine-9ca8e43e5.txt`,
  `P157-{llama,gdn,kda}-engine.txt` and on the goldens `tests/golden/derivation/`), and an executed test with a negative control.
- **Lean**: the statements worth formalising, tied to the engine computation, with the repo declarations to reuse.

