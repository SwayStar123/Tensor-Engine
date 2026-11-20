# P140 — Sinkhorn: the sharp rate σ₂(B∞)² for n ≥ 3, and attainment lower bounds

You are a research mathematician with read access to the Tensor Engine repository (current directory). Read CLAUDE.md first; it is binding.

- Do not run tests, builds, Lean or training. Tiny numpy sanity checks of a formula are fine.
- Write the complete answer in your reply.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces.
- The givens are refereed; take them as given. Answers are under `results/pro_answers/` and referee reports under `results/pro_answers/verify/`.

## Givens
- `sinkrows-fable.txt` + `verify/sinkrows.md`: Theorems R, R0, M and C at rate λ². At ε = 0 the rate is tanh²(Δ/4). The bound has the shape (a+bK)ρ^(K−1), attained at n = 2.
- `sinkhorn-fable.txt` + `verify/sinkhorn.md`.
- Lean: `formal/` (grep Sinkhorn, Oscillation, crossRatio_tv, sweep_contract).

## Targets
1. Prove the sharp per-iteration rate σ₂(B∞)², with B∞ the limiting doubly stochastic matrix, for the row and column-sum sensitivities of K-step Sinkhorn for every n ≥ 3. Give explicit constants and the ε dependence. If it is false, give the sharp rate.
2. A matching lower bound beyond n = 2: attainment of the T3 channel with constant ≍ K ρ^(K−1).
3. What this certifies for mHC's mixing-only parameters at V4.1's K = 20 (the crossover depth), and the Lean route (halfstep_two_var and the rest).
