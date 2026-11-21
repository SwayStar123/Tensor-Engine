# P239 — Stated sweep, batch 10: grown depth transport (grown-map near identity / attainment, depth coherence)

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
- `grown-map near identity` (50), `grown-map attainment` (51), `depth coherence policy` (52), the `grown update operator` family
  (54: sign / independent / fractional / decay / retraction).
- Reach: Llama and V4.1 (1 330 reads each), 37-65 grid sections.

## Givens and prior work
- P162 (`verify/P162.md`: depth coherence ρ_T PROVED undetermined — population pair, secant 1.29 outside [1/2, 1]; a TP route is
  constant estimation, rejected — do not reopen; only the policy's checkable consequences are in scope), P158 (`verify/P158.md`,
  HORTH), the HDEPTH / InitHolder Lean work (`formal/TensorEngine/Proofs/HDepth/`, `Proofs/TrainedDeep/`, `RESEARCH_QUEUE`),
  `claims/grown_map.py` (NORMALIZED_UPDATE_OPERATOR, GROWN_BLOCK_JACOBIAN, GROWN_STEP_CERTIFICATE), `assumptions.py:853-927`.
  P213 (running) handles the refutation for fans that shrink along an axis — out of scope here.

## Targets
1. **Common-event K/L.** sol's batch target: one common-event K/L bound for the full Jacobian perturbation of a supported trained
   pre-norm block, including the sandwiched gate term W2⁰ (D − D0) W1⁰ and the transform, decay and retraction components that
   actually execute, so `grown-map near identity` becomes a theorem under certified per-matrix operator readings.
2. **Per-matrix operators.** For sign and independent updates the per-matrix operator readings are distributional (Bai–Yin, the
   Gaussian sign model): give a samplewise bound on a common event over depths, or the minimal check.
3. **Attainment**: when the coherent grown-map depth sum is attained (lower side), from structure.

Final targets for every name in the batch:
- **Verdict per name**: DERIVABLE / PROVABLE (theorem + hypotheses the engine can certify) / CHECKABLE (the exact test on the
  user's module or data, its null, its negative control) / STAYS STATED (why, with the counterexample showing no structural
  answer exists). A partial result names the sub-case it settles (e.g. init only, one primitive family) and what the engine
  should then state for the rest.
- **Engine change** per settled name: file:line, what replaces the `Stated` (a `Decided`, a claim, a check in validate.py),
  which derivations stop listing it (count on the release renderings `results/pro_answers/P156-engine-9ca8e43e5.txt`,
  `P157-{llama,gdn,kda}-engine.txt` and on the goldens `tests/golden/derivation/`), and an executed test with a negative control.
- **Lean**: the statements worth formalising, tied to the engine computation, with the repo declarations to reuse.

