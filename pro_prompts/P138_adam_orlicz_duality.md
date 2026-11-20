# P138 — Adam long training at every ε: an Orlicz duality, and the fixed-set aligned-rows hypothesis

You are a research mathematician with read access to the Tensor Engine repository (current directory). Read CLAUDE.md first; it is binding.

- Do not run tests, builds, Lean or training. Tiny numpy sanity checks of a formula are fine.
- Write the complete answer in your reply.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces.
- The givens are refereed; take them as given. Answers are under `results/pro_answers/` and referee reports under `results/pro_answers/verify/`.

## Givens
- `hypH-fable.txt` + `verify/hypH.md`: Theorem S proves order-one uniform-in-time Adam with the first layer trained, for ε ≤ 4.5e-8, via an ℓ^∞/ℓ¹ duality.
- `n1-fable.txt` + `verify/n1.md`, and `adameta0-fable.txt` + `verify/adameta0.md`.
- Lean: `formal/TensorEngine/Proofs/UniformInTime/Adam/`.

## Targets
1. The Orlicz duality interpolating ℓ^∞ and ℓ² for Adam weights, with Φ(x) = |x| − (ε/ρ)log(1+ρ|x|/ε).
   - Make f/N(a) monotone for every ε, giving the order-one theorem for all ε, including ε ≥ Y and the range in between.
   - Put the anchor at ⟨|z₀|⟩, with the best constants you can get; the answer expects c ≈ 2^-20.
2. Uniformity as β₂ → 1, and the case β₂ ≤ β₁.
3. The fixed-set form of H (one positive-mass set of rows aligned with a margin for all time): prove or refute.
