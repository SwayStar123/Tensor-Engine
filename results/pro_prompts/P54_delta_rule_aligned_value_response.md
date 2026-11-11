I need one bound on the erasing delta rule: how strongly its read responds to a value change that is the same at every position. A scaling engine reads the erasing scan's change rules with an aligned (coherent) memory of n/h positions; its validation misses on them, and a likely reason is that aligned keys erase each other. It will be formalised in Lean 4 + Mathlib.

Give the complete result with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If the target is false, give the counterexample and the strongest true replacement.

## Setting
Unit keys u_1..u_T ∈ ℝ^n, θ ∈ (0, 2), h = θ(2 − θ), A_s = I − θ u_s u_sᵀ, P_{T:s+1} = A_T ⋯ A_{s+1} (P_{T:T+1} = I). The read's response to a common value change is R = Σ_{s ≤ T} P_{T:s+1} u_s (times θ/‖k‖ and the change), and to a value change δ_s at position s it is Σ_s P_{T:s+1} u_s δ_sᵀ.

## Take as given (proved; quote, do not re-derive)
- Write–erasure telescoping (deterministic, any unit keys; formalised on the executed scan on PR #162's branch): I − P_{T:1}P_{T:1}ᵀ = Σ_s P_{T:s+1}(I − A_sA_sᵀ)P_{T:s+1}ᵀ, I − A_sA_sᵀ = h u_s u_sᵀ, hence Σ_s (qᵀP_{T:s+1}u_s)² ≤ ‖q‖²/h for every q, uniformly in T and the keys.
- Direct computation: identical keys give ‖R‖ = |1 − (1 − θ)^T|/θ ≤ 2/θ; orthonormal keys (T ≤ n) give ‖R‖ = √T, so √n at T = n.

## Target
1. sup over unit key sequences of ‖R‖ as a function of T, n, θ; and the same sup restricted to key sequences whose Gram G = (u_sᵀu_r) has a given spectrum (or a given effective rank tr(G)²/tr(G²)).
2. For keys drawn iid from a law with covariance Σ (E uuᵀ = Σ, tr Σ = 1), E‖R‖² as T → ∞, in terms of Σ and θ, and its concentration.
3. Consequence: the coherent memory of a common value change is Θ(min(T, ‖R‖²)) positions; state when it is n/h, when Θ(1/θ), and the crossover.

Beyond: the same with per-channel decay D_s (A_s = (I − θu_su_sᵀ)D_s, ‖D_s‖ ≤ 1).
