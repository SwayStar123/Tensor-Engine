I need one lemma about the read of a linear-attention / gated-recurrence state when the keys and values project the same inputs. A scaling engine reads the init read scale of such a scan from it; today the identity below is cited, not proved. It will be formalised in Lean 4 + Mathlib.

Give the complete result with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If the target is false, give the counterexample and the strongest true replacement.

## Setting
Inputs x_1..x_T iid uniform on the radius-√d sphere in ℝ^d, Gram C_sr = x_sᵀx_r/d (C_ss = 1). Deterministic weights w_s ≥ 0, H_1 = Σ w_s, H_2 = Σ w_s². Q = wᵀ(C∘C)w = Σ_{s,r} w_s w_r C_sr².

## Take as given (proved; quote, do not re-derive)
- With independent Gaussian W_q, W_k, W_v (entries N(0, σ²/d)) and deterministic inputs and weights, E o_j² = nσ_q²β²σ_k²σ_v²·Q, and max(H_2, H_1²/d) ≤ Q ≤ H_1².

## Target
1. E Q = (1 − 1/d)H_2 + H_1²/d exactly (from E C_sr² = 1/d for s ≠ r), and Var Q exactly, as a function of d, H_2, H_1, Σ w_s³, Σ w_s⁴ (fourth moments of the uniform sphere).
2. A concentration statement: Q / E Q → 1 in probability along any joint sequence d, T → ∞ (state the condition on w, e.g. max_s w_s / H_1 → 0, if one is needed), with an explicit rate.
3. Consequence for the scale: E o_j² ≍ n·max(H_2, H_1²/d), i.e. the read's effective memory is max(N_eff^{1/2}, N_eff·d^{-1/2}) in RMS with N_eff = H_1²/H_2 at unit weights.

Beyond: the same for x_s = A z_s + ξ_s with a fixed-rank part A z_s (z_s in a fixed ℝ^r) plus isotropic noise ξ_s — the interpolation between the fixed-rank (Q ≍ H_1²) and the spherical case.
