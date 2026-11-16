I need the O(1/m) expansion, with an explicit remainder, of the first-step gain and curvature of a held-out cross-entropy loss under one sign-descent step on a residual branch's output matrix, for general vocabulary size K and nonzero logits. A scaling engine uses it as an exact test fixture. The result will be formalised in Lean 4 + Mathlib.

Give complete results with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If a target is false, give the counterexample and the strongest true replacement. Write everything in your reply; no attached files. If you settle the targets, go further: the strongest general statement you can prove.

- **Setting.** h = x + αW_o y and f = Rh, with ‖x‖²/m = C_x, W_o i.i.d. N(0, σ_o²/m) and R i.i.d. N(0, 1/m²). The
  target class is deterministic and the loss is cross-entropy. One sign-descent step on W_o with learning rate η/m.
  Declare the statistics S_y = ‖y‖₁/m and Q = ‖y‖²/m.
- **Using** the exact conditional rule E[a_s | h, f, y] and E[b_s | h, f, y] (the Gaussian projection given
  Zu = mf/‖h‖), give E a_s and E b_s to O(1/m), with explicit O(m⁻²) remainders, for general K and nonzero logits.
  Coefficients should be explicit in K, C_x, α²σ_o² and joint moments of (S_y, Q).
