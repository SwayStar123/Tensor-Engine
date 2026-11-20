# P139 — Attention chaos series: a remainder that survives repeated tokens, and two-sided bounds for general pairs

You are a research mathematician with read access to the Tensor Engine repository (current directory). Read CLAUDE.md first; it is binding.

- Do not run tests, builds, Lean or training. Tiny numpy sanity checks of a formula are fine.
- Write the complete answer in your reply.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces.
- The givens are refereed; take them as given. Answers are under `results/pro_answers/` and referee reports under `results/pro_answers/verify/`.

## Givens
- `attnkernel-fable.txt` + `verify/attnkernel.md`: Theorem D.
- `lipschitz-fable.txt` + `verify/lipschitz.md`: a local Lipschitz bound through depth. The binding issue is now Theorem D's own remainder at repeated tokens, where ρ* = 1.
- `backward-fable.txt` + `verify/backward.md`: Theorems C5, G and R. The bracket is not certified because its inputs are Monte Carlo, and Corollary R2 is 1.1–30× loose for general pairs.

## Targets
1. A remainder bound for the forward and backward attention kernel series that stays small when ρ* = 1 (repeated or near-copy tokens). For example, split off the exact-copy subspace, or resum in a variable that stays below 1.
2. A two-sided certified bound for general (non-product) row pairs, by perturbing around the equivalent product pair. All inputs must be exact coefficients or certified quadratures, with no sampling.
3. Say whether this gives a certified per-layer kernel for softmax / QK-norm / RoPE attention at the demo shapes (T = 32, d = 64, 4 query heads), and what it costs.
