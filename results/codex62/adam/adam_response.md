You are a research mathematician. Work only in this reply: no files, no tools needed. Give complete derivations and proofs; label each claim **proved**, **heuristic** or **numerical**; give explicit constants.

# Adam's learning-rate optimum on a quadratic with minibatch noise: a bounded, state-carrying response

## Setting

Minimise a quadratic risk R(θ) = ½(θ − θ*)ᵀH(θ − θ*) over θ ∈ ℝᵈ, H positive definite, with Adam (β₁, β₂ ∈ [0,1), ε ≥ 0, base learning rate η, a fixed horizon of S steps, optionally a warmup + cosine schedule η_s):

- stochastic gradient g_s = H(θ_s − θ*) + ξ_s, with ξ_s independent, mean zero, covariance Σ/B (B the batch size);
- m_s = β₁m_{s−1} + (1−β₁)g_s, v_s = β₂v_{s−1} + (1−β₂)g_s² (coordinatewise), bias-corrected m̂, v̂;
- θ_{s+1} = θ_s − η_s m̂_s/(√v̂_s + ε).

A common approximation freezes the preconditioner at initialisation, P₀ = diag(1/√v₀), and treats Adam as preconditioned SGD θ ← θ − ηP₀ m. That approximation fails badly in practice: coordinates whose gradient is tiny at init (e.g. projections feeding an L2 normalisation, or embedding rows of rare tokens with v₀ ≈ 0) get an enormous P₀ and become spuriously stiff, so the predicted optimal η is set by a fake stability edge 2/λ_max(P₀^{½}HP₀^{½}). Real Adam bounds each coordinate's step by about η/√(1−β₂) (and by η·|m̂|/√v̂ ≤ η·const), so no such stiffness exists.

## Targets

1. **The right linear response.** Derive Adam's effective per-coordinate response to a slowly moving mean gradient μ_i under noise of variance σ_i² (per coordinate), when v tracks the current gradient's second moment: the stationary mean of m̂/√v̂ as a function of the signal-to-noise ratio μ_i/σ_i and β₁, β₂. Give it in closed form or as an explicit one-dimensional integral, with its two limits (noise-dominated: ≈ μ_i/σ_i · c(β); signal-dominated: ≈ sign(μ_i)) and the transition. State hypotheses (e.g. Gaussian noise, β₂ → 1 slow-v approximation) and the error of each approximation.
2. **The risk under that response.** Using target 1 as a state-dependent preconditioner P(θ) that is bounded (|step_i| ≤ η·C), derive the expected risk after S steps on the quadratic, R_S(η), at least in the regime where each eigen-direction is either noise-dominated or signal-dominated, and the optimal η*. Show explicitly that the spurious stiffness of the P₀ model disappears, and where the true stability limit (if any) of Adam on a quadratic lies.
3. **When the frozen-P₀ model is valid.** Give a criterion on (μ_i/σ_i at init, the horizon S, β₂) under which freezing the preconditioner at init predicts η* within a factor of 2, and a counterexample outside it.
4. **Beyond.** If the risk is not quadratic but a softmax cross-entropy in a linearised (frozen-feature) model, what changes in targets 1–3? Is the optimum still determined by a bias–noise balance, and what replaces the quadratic's curvature?

Be ambitious and go beyond these targets where the mathematics leads. For any target that is false, give the counterexample and the strongest true replacement.
