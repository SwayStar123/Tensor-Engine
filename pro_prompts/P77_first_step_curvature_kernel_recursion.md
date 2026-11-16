I need an exact, deterministic formula, a layer-by-layer recursion in the infinite-width limit, for the first-order gain and the curvature of the held-out loss along one optimizer step at initialisation. It must cover a transformer-type network with softmax attention, RMS/Layer normalisation and a gated delta-rule recurrence. The result will be implemented as an engine rule and later formalised in Lean 4 + Mathlib.

Give the complete result with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. Write proofs at a level that can be formalised: explicit constants, named lemmas. If part of the target is false or has no finite-dimensional deterministic form, say exactly which part, prove that, and give the strongest true replacement, with the dimension and an error bound for any integral that remains. Go as far as you can: if the whole target falls, also do the natural generalisations (other optimizers, more steps).

### Setting
- **Width.** Width n → ∞ along one scaling axis. Hidden dimensions are multiples r·n with fixed ratios r. The batch size B, sequence length T, number of layers, and head count or head dimension that do not scale are all fixed.
- **Initialisation.** Weights are drawn i.i.d. Gaussian, W_ij ~ N(0, σ²/fan_in). The output and readout use μP-type scaling: readout variance 1/fan_in² (or a zero-initialised readout; treat both). Biases and gains start at their usual inits (0 and 1).
- **Block types.** The network is a residual stream x^{ℓ+1} = x^ℓ + α · F_ℓ(Norm(x^ℓ)), with α = L^{-γ} fixed here (fixed depth). Each F_ℓ is one of:
  - (M) an MLP: W_down φ(W_up z) or a gated SwiGLU, with φ an elementwise nonlinearity (polynomially bounded, a.e. differentiable);
  - (A) causal softmax attention over the T positions: q = W_q z, k = W_k z, v = W_v z, scores s_{tu} = ⟨q_t, k_u⟩/d (μP 1/d scaling), optionally with RMS/L2 normalisation of q and k, softmax over u ≤ t, output W_o Σ_u p_{tu} v_u;
  - (D) a gated delta rule over the T positions: S_t = α_t S_{t−1}(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ, output o_t = S_t q_t, followed by an RMS norm of o_t and W_o. Here α_t ∈ (0, 1) is a decay gate (scalar per head, or per channel for the KDA variant), β_t ∈ (0, 1) is a sigmoid gate, and q_t, k_t are L2-normalised.
- **Norm.** RMSNorm(z) = z / sqrt(ms(z) + ε), with a gain; LayerNorm also subtracts the mean. ε > 0 is fixed.
- **Loss.** Cross-entropy of a readout over a fixed vocabulary of size K. The data law is fixed and declared: inputs are token embeddings, and targets come from a fixed law with signal, for example a skewed law. Under uniform random targets at a μP init, a → 0; handle that case as a statement.

### The quantity
Fix a parameter group h, for example all W_up of block ℓ. The optimizer's first step from init θ₀ on a training batch gives the update θ_h ← θ_h − c · η_h · u_h, where η_h is the group's width-scaled learning-rate factor and u_h is the step direction. Do two optimizers:
- **SGD:** u_h = ∇_h L_train(θ₀).
- **Adam's first step, or sign descent:** u_h = sign(∇_h L_train(θ₀)) entrywise, or g/(|g| + ε_Adam).

Let L_held(c) be the expected loss on an independent held-out batch after that step. Define:
- a_h = −dL_held/dc at c = 0 (the first-order gain);
- b_h = d²L_held/dc² at c = 0 (the curvature);
- κ_h = E[b_h]/E[a_h], so the optimal step multiplier is c* = E[a_h]/E[b_h] in the quadratic model.

### Targets
1. **The width limit.** Prove that lim_{n→∞} of the suitably normalised E[a_h] and E[b_h] exist, with a rate, and identify them in Tensor Programs terms. Each is an expectation over the joint Gaussian limit law of the forward and backward variables.
2. **A deterministic recursion for the limit of E[a_h]**, propagated layer by layer through (M), (A), (D) and the norms, for SGD and for the sign step. Give the per-primitive maps of forward covariances, backward covariances, and the cross terms the step creates.
   - Where a map needs an expectation of a nonlinear function of jointly Gaussian variables, give it in closed form if one exists. If not, give a low-dimensional integral and state its dimension.
   - For (A): the joint law over the T positions, and what dimension the softmax expectation needs.
   - For (D): the scan.
3. **The same for E[b_h].** Split b into the Gauss–Newton part (the squared output change, weighted by the loss Hessian) and the network-curvature part (the second derivative of the network along u_h). Give both as deterministic recursions, using the neural-tangent-hierarchy-type objects this needs. Then say exactly which of them have finite-dimensional closed forms, and which need integrals of dimension growing with T.
4. **The degenerate norm row.** In (D), o_t at t = 0 is S_0 q_0 = β_0 v_0 (k_0 · q_0). This can be near zero, in which case the RMS norm's backward at that row is ε-dominated. Give the exact limit contribution of such rows to a and b. Does it vanish, stay O(1) or diverge as ε → 0? Say whether per-row handling makes the limit well defined.
5. **The cross-architecture ratio.** For two networks that share their embedding, MLP blocks, readout and data, and differ only in replacing some (A) blocks by (D) blocks, give κ_h^{(A)}/κ_h^{(D)} for the shared groups (the readout and the MLPs) and for the matched groups (W_o of the replaced block). Simplify wherever the shared parts cancel.

Constants should be explicit. Where a quantity reduces to a finite-dimensional Gaussian integral, say so with its dimension, so it can be computed by quadrature with a bound.
