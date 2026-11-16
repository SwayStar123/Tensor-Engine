I need the ε → 0 limit and convergence rate of the expected sign of a sum of sharply peaked kernels. It is the first-step gain of one degenerate row (position 0) of a gated delta-rule layer under sign descent when the training gradient has no regular background. The result will be formalised in Lean 4 + Mathlib.

Give complete results with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If a target is false, give the counterexample and the strongest true replacement. Write everything in your reply; no attached files. If you settle the targets, go further: the strongest general statement you can prove.

Definitions: K_{ε,u}(s) = ε/(ε+us²)^{3/2}; ω_r = ∫|p_r(s)−p_r(0)|/s² ds.

- **Setting.**
  - Independent s_1, …, s_m, each with an even density p_r: C² near 0, p_r(0) > 0, ω_r < ∞.
  - Fixed u_r > 0 and fixed a_r ≠ 0.
  - F_ε = E sign(Σ_r a_r K_{ε,u_r}(s_r)).
- **Prove** F_ε → F_0 = E sign(Σ_r a_r u_r^{-3/2}|s_r|^{-3}), and find the order and coefficient of F_ε − F_0. Numerically, for m = 2, d_k = 8, the slope is 0.93 over ε = 1e-4…1e-10; decide between ε and ε log(1/ε).
- **The coincident version.** Give the same for T_ε = E[K_{ε,u_1}(s_1) sign(Σ_r a_r K_{ε,u_r}(s_r))].
- Explicit remainders; label each claim.
