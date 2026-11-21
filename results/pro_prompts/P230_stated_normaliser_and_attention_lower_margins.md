# P230 — Stated sweep, batch 1: normaliser and attention lower margins (radial share, norm eps dominance, spread attention, head scores)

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
- `bounded radial share` (P201 rank 15) and `... beyond the sample` (12); `norm eps dominance` (14) and `... beyond the sample` (13);
  `spread attention` (23) and `... beyond the sample` (24); `head-averaged scores` (32); `integrable normalised read` (36, GDN / KDA).
- Reach: ranks 12-15, 23-24 are on every release derivation (3 052 reads each) and 100-130 grid sections; 32 on Llama / GDN / KDA
  (1 890); 36 on GDN / KDA (1 722).

## Givens and prior work
- P39, P42, P43, P49 (+ `verify/p49-retry.md`), P51 §4, P141, P151 (`verify/P151.md`: fixed-ε regularised limit; option B
  DECIDED by the CTO: gate the tail guard on `_floor == 0` plus a `FIXED_EPS_PARTICLES` premise — do not reopen), P168
  (`verify/P168.md`), `verify/normstat.md`; `Proofs/TransposeBounds.lean:32`, `Proofs/Positivity.lean:219-360`,
  `Proofs/SpreadAttention.lean`, `Proofs/HeadScores.lean:8`; `docs/findings_log.md:1094,1188,1349,1366,1381,1389,2030`.
- The base-build checks already shipped: `bounded_radial_share`, `norm_eps_dominance`, `spread_attention` (`assumptions.CHECKS`,
  `validate.py`). What stays stated is mostly the **"beyond the sample"** remainder: the property at widths / depths / steps the
  base build did not sample.

## Targets
1. **From the sampled check to the scaling family.** For each of the three check families, find the weakest structural
   property under which a check passing at the base build (with its margin) implies the property along every ray of the
   declared axes (width, depth, heads, sequence), at init and through training at the derived rules: e.g. a monotone or
   scale-covariant statistic, a law that the derived init makes width-invariant, a margin that the derived lr keeps. Prove
   it, or give the counterexample family (a check that passes at base and fails at 4x width) and the strongest true
   replacement (a check at two base widths with a certified extrapolation, theory-only, no fit).
2. **Lower margins after normalisation.** sol's batch target: two-sided ε-regularised backward moments for a conditioned
   row law with explicit lower statistic and surviving cotangent-projection margins (the radial / tangential split of
   `bounded radial share`), uniform in width; the trained-phase version over the derived rays.
3. **Attention.** Certify a bounded score-range regime and centred-cotangent margin over the target rays for spread attention;
   head-averaged scores beyond canonical SGD (Adam, Muon at the derived rules) as a fixed-step mean-square statement.

Final targets for every name in the batch:
- **Verdict per name**: DERIVABLE / PROVABLE (theorem + hypotheses the engine can certify) / CHECKABLE (the exact test on the
  user's module or data, its null, its negative control) / STAYS STATED (why, with the counterexample showing no structural
  answer exists). A partial result names the sub-case it settles (e.g. init only, one primitive family) and what the engine
  should then state for the rest.
- **Engine change** per settled name: file:line, what replaces the `Stated` (a `Decided`, a claim, a check in validate.py),
  which derivations stop listing it (count on the release renderings `results/pro_answers/P156-engine-9ca8e43e5.txt`,
  `P157-{llama,gdn,kda}-engine.txt` and on the goldens `tests/golden/derivation/`), and an executed test with a negative control.
- **Lean**: the statements worth formalising, tied to the engine computation, with the repo declarations to reuse.

