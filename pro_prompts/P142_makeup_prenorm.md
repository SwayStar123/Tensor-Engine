# P142 — Is the trained stream makeup depth-free in pre-norm stacks?

You are a research mathematician with read access to the Tensor Engine repository (current directory). Read CLAUDE.md first; it is binding.

- Do not run tests, builds, Lean or training. Tiny numpy sanity checks of a formula are fine.
- Write the complete answer in your reply.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces.
- The givens are refereed; take them as given. Answers are under `results/pro_answers/` and referee reports under `results/pro_answers/verify/`.

## Givens
- `makeup-fable.txt` + `verify/makeup.md`: the premise is false in one single-read toy class and true in another. "Purity" exists only in the toy class, so keep the premise exact on the tuned optimum.
- The p134c answers + `verify/p134c.md`: the gauge, and that the exponent is ½ d log Q_T/d log L iff the makeup is depth-free.
- PR #351 (branch `cl-stream-share-depth`, `research/stream_share_depth/REPORT.md`): the per-step closed form is rejected, and the share account is consistent but not established. Measured ρ_T gives an exponent of −0.66 vs −0.69 ± 0.18 measured.

## Targets
1. In the width-limit pre-norm stack with intermediate normed reads (not a single final read) under Adam's first-order dynamics, determine whether the loss-optimal embedding:branch makeup is depth-free. If not, give its depth law and the corrected exponent.
2. The weakest premise checkable from the user's own run that makes the engine's factor [L(1+(L−1)ρ_T)]^-½ exact, stated without a tuning scan.
3. A cheap, decisive CPU experiment with pre-registered predictions.
