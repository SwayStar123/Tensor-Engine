I need the batch-size exponent of the optimal learning rate for a momentum-filtered, scale-invariant optimizer (Muon's Newton–Schulz step) on a noisy quadratic, including the leading correction from the step map's nonlinearity in both the mean and the noise of the update. A scaling engine derives lr ∝ √(B/D) from linear response; numerically the exponent is off by about +0.07 at momentum 0.95, and the offset does not decay with duration. The result will be formalised in Lean 4 + Mathlib.

Give complete results with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If a target is false, give the counterexample and the strongest true replacement. Write everything in your reply; no attached files. If you settle the targets, go further: the strongest general statement you can prove.

- **Setting.**
  - Minimise f(x) = (h/2)‖x‖² over x ∈ ℝ^{m×n}, with gradients g_t = h x_t + ξ_t and ξ_t iid N(0, σ²I).
  - The update is x_{t+1} = x_t − η Φ(u_t), where u_t is a stationary linear filter of past gradients with constants c = Σw and v = Σw².
  - Φ is odd and 0-homogeneous. For a unit matrix e and G ~ N(0, I): E Φ(ae + G) = a j L(a) e + (off-direction terms), with L(a) = 1 − κa² + O(a⁴).
  - Noise ratio: V(a) = E‖Φ(ae+G) − EΦ(ae+G)‖² / E‖Φ(G)‖² = 1 − νa² + O(a⁴).
- **Protocol.** Move along B → λB, K → K/λ, with σ² ∝ 1/B and total samples fixed. Let η*(B) minimise the expected final loss after K steps from x₀, where ‖hx₀‖/(σ√(mn)) = r₀ at B = 1.
- **Ask.**
  - Derive d log η*/d log B = ½ + Δ to leading order in κ and ν, in the continuous-time (SDE) limit, ignoring the filter's lag.
  - Give Δ as an explicit functional of r₀, the optimal-learning-rate trajectory and ρ = c/√v.
  - Decide whether Δ tends to a nonzero constant as K → ∞ at fixed r₀. Numerics: Δ ≈ 0.07 at ρ = 5.74, r₀ = 0.1, for K from 512 to 8192.
  - Label every claim proved or heuristic.

