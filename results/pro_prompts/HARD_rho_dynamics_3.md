# Round 3: ρ at the shipped optimizer (for the swarm that wrote HARD_rho_dynamics{,_2}-claude)

Round 2 is refereed: `results/pro_answers/verify/HARD_rho_dynamics_2.md` on branch `cl-referee-rho2` (443ece5). Read it
first. CLAUDE.md is binding. No builds or training on the owner's PC.

**Accepted:**
- Theorem A for networks at T=1, B=1, exact sign and exact ReLU, via `netsor_measurable_master_rate_identity`;
- fixed-point existence and the exact uniqueness criterion;
- the step-one √L bound at the ρ=0 end.

**Rejected or corrected:**
- **The "solver artefact" explanation of the period-2 case.** The trained map has a steep stretch at n=256, and the
  two-root seed's single root is unstable.
- **"13 of 14".** The counts are 13/12/13 at T=2/5/20, and the exception moves: η=3 fails at T=20.
- **The Cauchy–Schwarz P+ replacement.** It is a measurement identity, not a statable premise.
- **Section 4's attention labels.** They are too strong:
  - "only if sbar ≠ 0" has a counterexample;
  - "sign-balanced" is misnamed;
  - the vector-read claim is false (rank-2 counterexample);
  - the Q/K correction takes the shipped model out of 4.2's scope.
- **The Lean is not fit to merge:**
  - its only witness is width 1 and deterministic, which fails the quality bar;
  - it verifies nothing `depth_coherence` computes;
  - it can't bridge through `hdepth_of_flow`;
  - it needs a rebase onto PR #372's restated HDEPTH.
- **The drafted patch:** do not apply it.

## Targets, in order
1. **The exchange at the shipped optimizer.** This is the referee's most valuable next step.
   - Redo Theorem A's network statement for Adam with the shipped ε > 0: a damped, not exact, sign step, at T=1, B=1.
     Read the ε exponent the engine actually ships from the goldens or a `derive_for` call on `origin/cl-train-v43`.
   - Then extend to B ≥ 2 where possible.
   - State exactly which hypotheses survive, and give the ρ₁ floor with constants.
   - If ε changes the picture (damping breaking the √L growth at some ε scale), say where.
2. **The period-2 / two-root behaviour, as a property of the trained map.** Characterise when the closed loop c ↦ ĉ
   loses single-valuedness or stability. Prove a criterion or give the region, since it bears on whether any
   depth-constant ρ exists.
3. **Section 4, corrected.** Restate the attention results at the right strength:
   - the recursion's scope: networks with no Q/K step;
   - the correct sbar condition, with the counterexample handled;
   - the mixed stacks the release models use, under the shipped Q/K ε.
4. **Lean fit to merge.**
   - Rebase onto PR #372's HDEPTH.
   - Replace the degenerate witness with a nondegenerate one (width n → ∞, random), or restate to what can be
     witnessed.
   - Bridge to an engine computation through a route that doesn't need the α=½ gains, or say precisely why none
     exists.
   - Meet the quality bar in `docs/cloud_tasks.md`, with no `sorry`, and give the build line and `#print axioms`.
   - Open a draft PR against `cl-train-v43` with the statement-quality table.

Label every claim **proved**, **heuristic** or **numerical**. Write `results/pro_answers/HARD_rho_dynamics_3-claude.txt`
on a pushed branch.
