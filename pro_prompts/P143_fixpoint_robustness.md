# P143 — Constant-robustness of least fixed points for piecewise-linear exponent systems

You are a research mathematician with read access to the Tensor Engine repository (current directory). Read CLAUDE.md first; it is binding.

- Do not run tests, builds, Lean or training. Tiny numpy sanity checks of a formula are fine.
- Write the complete answer in your reply.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces.
- The givens are refereed; take them as given. Answers are under `results/pro_answers/` and referee reports under `results/pro_answers/verify/`.

## Givens
- `fanir-fable.txt` + `verify/fanir.md`:
  - fan functions, with Theorems B, C and D correct;
  - the shipped candidate list is complete;
  - hypothesis (E) is false on mHC's cells;
  - the referee's go: a fan inside fixpoint.py, and a per-leaf derivation output.
- Code: `tensor_engine/fixpoint.py`, `exponents.py` and `solve.py` on branch `cl-v41-streams` (PR #348).

## Targets
1. Constant-robustness for systems. When the engine's exponent system has a jump face, which cells need a near-identity premise on the O(1) constants for the finite-size answer to equal the exponent answer? Prove it through the Bekić elimination stages (the one-variable case is done).
2. Characterise exactly which shipped rule kinds fail to commute with restriction to a ray (hypothesis (E)). Give a sound replacement, so the fan can eventually become a full exponent type.
3. The minimal engine change and its tests.
