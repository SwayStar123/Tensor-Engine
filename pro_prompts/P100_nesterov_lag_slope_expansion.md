I need the exact finite-duration correction to the batch-size exponent of the optimal learning rate for Nesterov momentum on a noisy scalar quadratic, as an asymptotic expansion with a rigorous bound. A scaling engine wants to state when the √(B/D) learning-rate rule holds within a tolerance from the filter's lag and startup alone. The result will be formalised in Lean 4 + Mathlib.

Give complete results with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If a target is false, give the counterexample and the strongest true replacement. Write everything in your reply; no attached files. If you settle the targets, go further: the strongest general statement you can prove.

- **Setting.** Per coordinate:
  - x_{t+1} = x_t − η_t[(1+β)g_t + β² m_{t−1}];
  - m_t = β m_{t−1} + g_t, with m_{−1} = 0;
  - g_t = h x_t + σξ_t, with ξ_t iid N(0, 1);
  - η_t = λ / (√v_t · σ), where v_t = (1+β)² + β⁴(1 − β^{2t})/(1 − β²);
  - the loss is E x_K².
- **Protocol.** Along B = 1, 2, 4, take σ = 1/√B, K = K₀/B and λ = c√B, and let c*(B) minimise the loss.
- **Ask.**
  - Give the asymptotic expansion of s(K₀) = ½ + d log₂ c* / d log₂ B in powers of 1/(K₀(1−β)), with explicit coefficients in h x₀/σ and β.
  - Prove a rigorous bound |s − ½| ≤ C / (K_min(1−β)).
  - Check against: β = 0.95, h = 0.1, x₀ = 1 gives s = 0.699, 0.517, 0.490 at K₀ = 128, 512, 2048; h = 0.025 gives 0.698, 0.542, 0.509.

