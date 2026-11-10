I need trained stream transport for a normalised (nGPT-style) residual stream at depth exponent α = ½, along the streams the training inputs execute, with the loss a function of the network output only. A scaling engine states this transport as an assumption on its α = ½ learning rates; the initialization part is proved, the sphere-wide version is false, and an auxiliary parameter loss can break the trained version. The remaining gap is the trained one with output losses. It will be formalised in Lean 4 + Mathlib.

Give the complete result with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with named lemmas, explicit hypotheses and constants. If the target is false, give the counterexample and the strongest true replacement.

## Setting
h_{l+1} = N(h_l + c·B_l(h_l)), N(x) = √n x/‖x‖, c = L^{-1/2}, B_l(h) = N(W_{b,l} φ(W_{a,l} h)) (branch floor ρ > 0 in the branch normaliser), φ with φ', φ'' bounded (and separately φ = ReLU), Gaussian init, inputs fixed. Training: K fixed steps of Adam (ε stated) at the α = ½ maximal-update rates (lr L^{-1/2} on W_a, W_b in the multiplier gauge), loss ℓ(f(h_L)) with f a fixed readout. Transport Z = sup_{l<m, u ∈ [0,1]} ‖∂h_m/∂h_l‖ along the interpolation between init and trained parameters, at the training inputs.

## Take as given (proved; quote, do not re-derive)
- Init transport along the training inputs is depth-uniform and subpolynomial in width (given an iid moving frame, stream ε = 0, branch floor ρ > 0; constants ∝ ρ^{-p}).
- Over the whole sphere, one block with φ = sin(x^k) amplifies like L^{-α} n^{(k−1)/2}.
- One Adam step on an auxiliary parameter loss can make data transport grow like n^a.
- Signed one-block stretch: log‖J_G v‖ ≤ c(⟨v, J_B v⟩ − ⟨q, b⟩) + 8(1+D)²c²(1+M)², so Z ≤ (π/2)exp(S_L + 8(1+D)²V_L); V_L is tight at fixed ρ.

## Target
Prove S_L (the signed sum Σ_l c⟨v_l, J_{B_l} v_l⟩ along the transported direction) is tight uniformly in L and subpolynomial in n after K Adam steps with an output loss — or give a counterexample in which backpropagation through W_{a,l+1} reproduces the steering correlation w·d ~ √n of the auxiliary-loss counterexample. State exactly which property of an output loss is used.

Beyond: whether V_L (or the average K_l·Λ_l) is tight uniformly in ρ, i.e. whether the transport constant depends on the branch floor at ρ → 0.
