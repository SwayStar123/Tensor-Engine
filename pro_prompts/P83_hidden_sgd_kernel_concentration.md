I need explicit width-rate concentration bounds for the tangent kernel and the second-order tangent tensor of a wide μP MLP's hidden weight matrix, under one SGD step at initialisation. A scaling engine uses a theorem of the form "if these two premises hold, the first-step gain and curvature of the held-out loss converge to their kernel formulas at rate n^{-ρ}". The premises are proved for no architecture yet, and this problem asks for them for the MLP. The result will be formalised in Lean 4 + Mathlib.

Give complete results with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit constants (no "for some C"). If a target is false, give the counterexample and the strongest true replacement. Write everything in your reply; don't put proofs in attached files. If you settle the targets, go further: extend them to a pre-norm residual MLP stack (x^{ℓ+1} = x^ℓ + α W_down^ℓ φ(W_up^ℓ RMSNorm_ε(x^ℓ)), with ε > 0 and depth fixed), and to SwiGLU.

## Setting
- **Network.** An L-layer MLP with width n: h¹ = W¹x, hˡ⁺¹ = Wˡ⁺¹ φ(hˡ), logits f = R φ(h^L). The input x ∈ ℝ^{d₀} has fixed dimension, with ‖x‖² ≤ d₀ M_x.
- **Activation.** φ ∈ C³, with |φ^{(j)}(u)| ≤ C_φ(1 + |u|)^{p} for j = 0..3.
- **Initialisation.** W¹ has entries N(0, σ²/d₀), hidden Wˡ have entries N(0, σ²/n), and the readout R ∈ ℝ^{K×n} has entries N(0, σ_R²/n²). The number of classes K is fixed.
- **The step.** Fix one hidden matrix W = W^ℓ. Take one SGD step at the μP learning rate η (η = Θ(1) in μP units) on a batch of B i.i.d. examples, with the direction frozen at init: θ(c) = θ₀ − c·η·∇_W L_train(θ₀).
- **Objects.**
  - J_n(x) ∈ ℝ^{K×(n×n)} is the Jacobian of the logits with respect to W.
  - The tangent kernel is K_n(x, z) = η J_n(x) J_n(z)ᵀ ∈ ℝ^{K×K}.
  - The second-order tangent tensor is T_n(x; x′, x″)[a, b] = η² D²_W f(x)[J_n(x′)ᵀa, J_n(x″)ᵀb] ∈ ℝ^K, for a, b ∈ ℝ^K.

## Targets
1. **Kernel concentration.** Prove (E ‖K_n(X, X′) − k(X, X′) I_K‖²_op)^{1/2} ≤ C n^{-1/2}, for X, X′ i.i.d. inputs and for X = X′. Here k is a deterministic scalar kernel; identify it in terms of the forward and backward NNGP recursions. Give C explicitly in L, K, σ, σ_R, C_φ, p and M_x. Say whether n^{-1/2} is sharp, with a matching lower bound if it is.
2. **Second-order tensor bound.** Prove sup_n ‖T_n(X; X′, X″)‖_{L²} < ∞ with an explicit bound, for the input patterns (X; X′, X″) (all independent) and (X; X′, X′). Say whether ‖T_n‖_{L²} → 0, and at what rate, under the μP readout scale.
3. **The readout cross term.** With R ↦ −R symmetry, E[r₀ᵀ T_n] = 0 exactly, where r₀ = 1/K − e_y. Bound E[(r_n − r₀)ᵀ T_n], where r_n = softmax(f) − e_y is the realised residual, explicitly in n.
