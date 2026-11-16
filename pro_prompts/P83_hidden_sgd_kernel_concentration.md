I need a quantitative width-transfer theorem for the first optimizer step of a wide μP residual network at initialisation. It should give explicit constants for the convergence of the logit tangent and second jet along the step, and the resulting rate for the held-out curvature. A scaling engine computes the first-step gain and curvature in the width limit. It has a proved transfer theorem of the form "if these four premises hold with constants E, M4, M_W and D, then gain and curvature converge at an explicit rate". The premises are proved for no architecture, and this problem asks for them. The result will be formalised in Lean 4 + Mathlib.

Give complete results with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit constants (no "for some C"). If a target is false, give the counterexample and the strongest true replacement. Write everything in your reply; don't put proofs in attached files. If you settle the targets, go further: add SwiGLU blocks, and causal softmax attention blocks with μP 1/d scores at fixed head dimension.

## Setting
- **Network.** A residual network of width n: x^{ℓ+1} = x^ℓ + α F_ℓ(RMSNorm_ε(x^ℓ)) for ℓ = 1..L, then a final RMSNorm_ε and logits f = R h ∈ ℝ^K.
  - RMSNorm_ε(z) = z/√(ms(z) + ε), with ε > 0 fixed and gains 1.
  - Blocks are MLPs F(z) = W_down φ(W_up z), with hidden width r·n and φ ∈ C³, where |φ^{(j)}(u)| ≤ C_φ(1 + |u|)^p for j = 0..3.
  - Depth L, batch size B, the number of positions, K and α are fixed.
  - The input embedding has bounded moments.
- **Initialisation (μP).** Weights are i.i.d. N(0, σ²/fan_in). The readout R ∈ ℝ^{K×n} is i.i.d. N(0, 1/n²), untied, and used only at the output.
- **The step.** One step from init on a training batch, using the *realised* cross-entropy residual: θ_h ← θ_h − c·η_h·u_h for one hidden group h, for example all W_up of block ℓ. Two cases:
  - u = g, SGD with the μP learning rate;
  - u = g/(|g| + ε_A) with ε_A/|g| = Θ(1) coordinatewise.
- **The jets.** On an independent held-out row, T_n = df/dc and W_n = d²f/dc², both at c = 0. T∞ is the deterministic Tensor Programs limit of T_n, and W_n⁰ is the same second jet with every training residual replaced by its zero-logit value 1/K − e_y.

## Targets
1. **Explicit premises.** Prove, with E, M4, M_W and D explicit in L, the polynomial bounds of φ, ε, α, σ, r and the input moments:
   - ‖T_n − T∞‖_{L²} ≤ E/√n;
   - sup_n E‖T_n‖⁴ ≤ M4²;
   - sup_n E‖W_n‖² ≤ M_W²;
   - E‖W_n − W_n⁰‖ ≤ D/√n.
2. **The curvature rate.** Let b_n = T_nᵀ H(f) T_n + r(f)ᵀ W_n, where r = softmax(f) − e_y and H = diag(p) − ppᵀ. Decide whether E b_n − lim E b_n = O(1/n). Numerically it is, for one hidden layer: n·(deviation) ≈ 8.7, stable over n = 16..1024. Prove it, or give a counterexample. Give the same for the gain a_n = −E[r(f)ᵀT_n].
3. **Sign descent.** Replace u by sign(g). Assume the normalised limit gradient G0 satisfies Pr(0 < |G0| ≤ t) ≤ L_G t^α and has no atom at 0. Give the best explicit rate for E‖W_n − W_n⁰‖ and for |E b_n − lim E b_n|. A heuristic derivation suggests O(n^{−α/(4(α+2))}). Improve it, or prove it sharp.
4. **Kernel form.** Identify the limit T∞ as a deterministic kernel contraction: for SGD, a product of forward and backward NNGP kernels; for damped Adam, E[X ψ(Y)] with X and Y jointly Gaussian. Give the kernel recursions through the RMSNorm and residual blocks explicitly.
