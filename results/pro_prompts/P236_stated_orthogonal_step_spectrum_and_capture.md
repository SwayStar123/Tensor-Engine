# P236 — Stated sweep, batch 7: orthogonal step spectrum and capture (Muon)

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
- `orthogonal_flat_spectrum` (43), `orthogonal saturated Newton-Schulz branch` (44), `post-filter normalisation memory class` (45),
  `row-space share` (46), `orthogonal input-covariance capture` (47), `damped normalisation floor` (48); `full_rank_gradient`.
- Reach: GDN / KDA / Llama Muon and V4.1 default (1 526 reads each), 35-63 grid sections.

## Givens and prior work
- P159 (`verify/P159.md`: rank / tokens crossover; MP with filtered aspect is FALSE, product-Wishart), P160 (`verify/P160.md`:
  Gaussian capture q + NS5 MP gain reproduces GDN gate data with no fit), P82, P91-P94 (susceptibility, momentum filter),
  P210 (running: fixed-memory batch / duration — out of scope here). `calculus.py:1554,2017,2066`, `capture.py:129,167`,
  `newton_schulz.py:156-170`.

## Targets
1. **Joint spectral law after the filter.** sol's batch target: a positive covariance-weighted action bound for executed damped
   NS5 after the shipped Nesterov filter under a declared joint frame and innovation law (product-Wishart per P159), giving
   flat spectrum, saturated branch and input-covariance capture as consequences with explicit constants.
2. **Checkable on the user's module?** Which of these the engine can test on a base-build gradient deterministically (e.g. the
   NS5 scalar map on the base gradient's singular values is exact and cheap: is a base-build spectral check plus a proved
   width-monotonicity enough?).
3. Row-space share and damped normalisation floor: derive from the declared data law or give the check.

Final targets for every name in the batch:
- **Verdict per name**: DERIVABLE / PROVABLE (theorem + hypotheses the engine can certify) / CHECKABLE (the exact test on the
  user's module or data, its null, its negative control) / STAYS STATED (why, with the counterexample showing no structural
  answer exists). A partial result names the sub-case it settles (e.g. init only, one primitive family) and what the engine
  should then state for the rest.
- **Engine change** per settled name: file:line, what replaces the `Stated` (a `Decided`, a claim, a check in validate.py),
  which derivations stop listing it (count on the release renderings `results/pro_answers/P156-engine-9ca8e43e5.txt`,
  `P157-{llama,gdn,kda}-engine.txt` and on the goldens `tests/golden/derivation/`), and an executed test with a negative control.
- **Lean**: the statements worth formalising, tied to the engine computation, with the repo declarations to reuse.

