I need the stationary signal-to-noise ratio of the momentum-filtered true gradient for Nesterov momentum on a noisy quadratic, where the signal is created by the iterate's own noise-driven fluctuation. A scaling engine uses this ratio to decide when a nonlinear optimizer step is in its linear-response regime. The result will be formalised in Lean 4 + Mathlib.

Give complete results with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If a target is false, give the counterexample and the strongest true replacement. Write everything in your reply; no attached files. If you settle the targets, go further: the strongest general statement you can prove.

- **Setting.** Per coordinate, at stationarity (t → ∞) with a fixed step size η:
  - x_{t+1} = x_t − η[(1+β)g_t + β² m_{t−1}];
  - m_t = β m_{t−1} + g_t;
  - g_t = h x_t + σξ_t, with ξ_t iid N(0, 1) and minimiser x* = 0;
  - v = (1+β)² + β⁴/(1−β²);
  - the filtered true gradient is f_t = Σ_j w_j h x_{t−j}, with w₀ = 1+β and w_j = β^{j+1}.
- **Ask.**
  - Give the stationary E f_t² / (vσ²) in closed form in β and ηh.
  - Give its leading behaviour as ηh → 0 with β fixed, and as β → 1 with ηh/(1−β) fixed.
  - Find when this self-induced ratio exceeds a given threshold W. Numerics: 0.1–0.2 at β = 0.95.
  - Bound the correlation between f_t and the noise inside the same filter window, which breaks the assumption that the filtered gradient is distributed as cμ + √v·G with deterministic μ.

