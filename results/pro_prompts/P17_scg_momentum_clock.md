# Is the momentum schedule α ~ T^{b−2/3} necessary for stochastic conditional gradient?

Please give complete proofs or explicit counterexamples. Label each part PROVED, REFUTED (with the counterexample), or
OPEN (with what you could show). State every extra hypothesis you need. Lower bounds must hold for the stated class,
not just for the given upper bound.

## Setting

Fix a dimension d, a norm ‖·‖ on ℝ^d with dual ‖y‖_* = sup_{‖x‖≤1}⟨y, x⟩, and constants L, μ, R, Δ, σ*, ρ > 0 with
‖x‖_* ≤ ρ‖x‖₂ for all x. For a batch size B let the class 𝓕_B consist of pairs (f, oracle) with f differentiable on
ℝ^d, f* = min f attained, and

  ‖∇f(x) − ∇f(y)‖_* ≤ L‖x − y‖ for all x, y;
  ‖∇f(x)‖_* ≥ μ(f(x) − f*) for all ‖x‖ ≤ R;
  f(0) − f* ≤ Δ;

the oracle returns at each query x an independent g with E g = ∇f(x) and E‖g − ∇f(x)‖₂² ≤ σ*²/B.

Algorithm (stochastic conditional gradient with momentum): x_0 = 0, m_0 an oracle sample at x_0; for k = 0, …, K − 1:
g_k an oracle sample at x_k; m_{k+1} = (1 − α)m_k + αg_k; d_{k+1} any element of argmin_{‖d‖≤1}⟨m_{k+1}, d⟩ (the
supremum below ranges over this choice too); x_{k+1} = (1 − β)x_k + βηd_{k+1}. So ‖x_k‖ ≤ η for all k.

Scaling: a budget T → ∞, B = T^b with 0 < b < 2/3, K = T/B (rounded), α = min{1, T^a} with a ≤ 0. Define

  E_T(a) = inf_{β ∈ (0, 1), η ∈ (0, R]} sup_{𝓕_B} E[f(x_K) − f*],  e(a) = liminf_{T→∞} −log E_T(a)/log T.


## Questions

1. Determine e(a) for a ≤ 0 (or give matching upper and lower bounds on it).
2. Is e maximised exactly at a = b − 2/3? If not, where, and is the maximiser unique?
3. In particular: does a = −(1 − b) (α ∝ 1/K, memory a fixed fraction of the run) give e strictly below the maximum?

## Given results (you may use them)

- **Published upper bound (a fixed problem with the KL inequality assumed on all of ℝ^d).** Let f be L-smooth in the
  sense above on all of ℝ^d, satisfy ‖∇f(x)‖_* ≥ μ(f(x) − f*) for all x ∈ ℝ^d, and let the oracle variance be at most
  σ² = σ*²/B. Let m_0 be an oracle sample at x_0 and c > 0. Choose

    β = c/K,  η = (2e^{3c/2}/(μc))·log(2(f(x_0) − f*)/ε),  2‖x_0‖ ≤ η,
    α = min{1, (εμ)²/((32ρσ)²e^{3c})},
    K = max[2c, max{1/2, 128Le^{3c}/(εμ²), 32ρσe^{3c/2}/(εμ), 128Le^{6c}(32ρσ)²/(μ(εμ)³),
                    (32ρσe^{3c/2})³/(εμ)³}·log(2(f(x_0) − f*)/ε)].

  Then E[f(x_K) − f*] ≤ ε. Its corollary: with K = T/B iterations the attainable error is, up to numerical and
  logarithmic factors, ε = max{LB/(μ²T), (Lρ²σ*²/(μ⁴T))^{1/3}, ρσ*/(μ(T²B)^{1/6})}; for 0 ≤ b ≤ 2/3 the middle term
  dominates, ε ~ T^{−1/3}, and α ~ ε²B ~ T^{b−2/3}.
- **Caveat on that bound (derived, not yet independently reviewed).** Global L-smoothness plus the global KL
  inequality forces f constant (the KL inequality gives exponential growth of f − f* along steepest-ascent paths,
  smoothness at most quadratic). The proof only uses the KL inequality at iterates, i.e. on the ball ‖x‖ ≤ η, and its
  contraction step needs μηc/(2e^{3c/2}) ≥ log(2Δ/ε), i.e. μη ≥ 3e·log(2Δ/ε) at the best c = 2/3. With the KL
  inequality only on ‖x‖ ≤ R, following steepest ascent from 0 for path length R shows that every member of 𝓕_B
  has g(0) = f(0) − f* with g(0)(e^{μR} − 1) ≤ √(2L·g(0))·R + LR²/2 (so g(0) is small when μR is large; constant f
  always belongs). Under μR ≥ 3e·log(2g(0)/ε) this forces g(0) ≲ ε^{0.89}(L/μ²)^{0.11} up to logarithms, so the
  published bound says nothing about this class as ε → 0 with the constants fixed: the question is about 𝓕_B itself,
  with R fixed.
- **Numerical evidence (not proof, a different criterion).** On fixed noisy quadratics (diagonal curvature, Gaussian
  noise, sign map as the minimiser for the ℓ∞ ball, β-decay dropped, m_0 = 0, step held ∝ 1/K) the loss-optimal α
  (best average loss, not worst case) scaled as K^{−0.48…−0.55} and B^{+0.44…+0.52} at B = 1, neither T^{b−2/3}'s
  K^{−2/3}B^{1/3} nor K^{−1}. At B = 64 a brute-force optimum (numerical only, 4096 seeds) gave K^{−0.52}, B^{+0.36},
  and B^{−0.80} at fixed T. In a family whose curvature shrinks like T^{−1/2} it scaled as K^{−1}B^0 at B = 1.
