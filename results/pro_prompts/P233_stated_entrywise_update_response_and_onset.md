# P233 — Stated sweep, batch 4: entrywise update response and onset (sign coherence, attained step, P_eff, ε below the gradient)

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
- `conditionally Gaussian update coherence` (16), `attained step magnitude` (17), `tested-use noncancellation` (28), `declared P_eff`
  (29), `attainment step undetermined` (30), `eps below the trained gradient` (31).
- Reach: 16-17 every release derivation, 126 grid sections; 28-29 all but V4.1 default (99 grid); 30-31 V4.1 and KDA.

## Givens and prior work
- P59 (`verify/p59.md`: restricted oracle bounds; built fraction and derived attainment step in flight — do not redo), P161
  (`verify/P161.md`: conditional action decomposition, the `use_kernels.coherence` ratio-of-expectations bug), P48, P164
  (`verify/P164.md`, routed ε exposure), P168 (`verify/P168.md`: weighted base log-slope + overshoot budget for ε),
  `docs/findings.md` on P_eff; `claims.SIGN_UPDATE_COHERENCE`, `claims.SIGN_RESPONSE_SUM`, `rules.py:352` `update_gains`.

## Targets
1. **P_eff from the graph.** `declared P_eff` is a declaration: derive the sign-update's effective positions from the graph and
   declared data law where possible (positions, routed exposure, attention's effective count), or give the minimal declaration.
2. **Tested-action lower bound.** sol's batch target: a finite-step tested-action lower bound for executed Adam (damping, zero
   atoms, β2 window) under a declared conditional input / history law, with a width-independent attainment step — the
   lower side `attained step magnitude` and `tested-use noncancellation` assert.
3. **Conditionally Gaussian coherence**: which activations / laws make μ = E[x sign G] the covariance-based P_eff up to π/2
   (proved cases), and a check on the user's module where not.

Final targets for every name in the batch:
- **Verdict per name**: DERIVABLE / PROVABLE (theorem + hypotheses the engine can certify) / CHECKABLE (the exact test on the
  user's module or data, its null, its negative control) / STAYS STATED (why, with the counterexample showing no structural
  answer exists). A partial result names the sub-case it settles (e.g. init only, one primitive family) and what the engine
  should then state for the rest.
- **Engine change** per settled name: file:line, what replaces the `Stated` (a `Decided`, a claim, a check in validate.py),
  which derivations stop listing it (count on the release renderings `results/pro_answers/P156-engine-9ca8e43e5.txt`,
  `P157-{llama,gdn,kda}-engine.txt` and on the goldens `tests/golden/derivation/`), and an executed test with a negative control.
- **Lean**: the statements worth formalising, tied to the engine computation, with the repo declarations to reuse.

