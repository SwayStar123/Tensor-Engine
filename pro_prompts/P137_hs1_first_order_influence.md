# P137 — First-order influence bound (HS1) for deep residual stacks at finite width

You are a research mathematician with read access to the Tensor Engine repository (current directory). Read CLAUDE.md first; it is binding.

- Do not run tests, builds, Lean or training. Tiny numpy sanity checks of a formula are fine.
- Write the complete answer in your reply.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces.
- The givens are refereed; take them as given. Answers are under `results/pro_answers/` and referee reports under `results/pro_answers/verify/`.

## Givens
- `crossgram-fable.txt` + `verify/crossgram.md`, `prenormhdepth-fable.txt` + `verify/prenormhdepth.md`, and `hdepthT-fable.txt` + `verify/hdepthT.md`.
- The shipped Lean hypothesis `PNHalf0.hdepth` (grep `formal/`) can take an additive form.
- The referee showed, by the Skorokhod isometry plus Young's inequality, that the additive form follows from first-order Hilbert–Schmidt influences of single init matrices alone (HS1).
- Numerics: κ is bounded on bounded-width rays, with a width-dependent constant (0.45–2.2).

## Targets
1. Prove (HS1) at every width, uniformly in depth L, including L ≫ n.
   - First for the deep linear residual stack at T = 1: ss_l = −χ Θ_l g_l, with the finite-width stream NTK as a matrix Markov chain.
   - Then for pre-norm two-matrix blocks x + c·Bφ(A·norm x), under SGD and Adam at T ≤ 2.
2. Break the "level-p needs level-p+1" hierarchy: find a closed finite family of trace moments, a martingale or decoupling argument, or a free-probability bound that closes.
3. State the resulting theorem in the exact shape `PNHalf0.hdepth` needs (additive form, 0 ≤ R), with the Lean route.
