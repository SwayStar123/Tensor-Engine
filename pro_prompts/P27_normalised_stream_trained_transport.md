I need a theorem that controls the trained normalised residual stream (nGPT-style hypersphere stream) uniformly in depth. A scaling engine currently states it as an assumption; the theorem would let the engine derive its depth rules for normalised streams instead. It will be formalised in Lean 4 + Mathlib.

Give the complete end-goal result with full proofs. Label every claim **proved**, **heuristic** or **numerical**, and use named lemmas with explicit hypotheses. If the target is false, give the counterexample and the strongest true replacement. Then go further: generalise, harden, or state the most valuable next result.

## Setting
Width n, depth L. Stream on the radius-√n sphere: h_{l+1} = Norm(h_l + c a_l ⊙ (Norm(F_l(h_l)) − h_l)), c = L^{−1/2}, Norm(x) = √n x/‖x‖ (stream ε = 0; branch normalisation with ε_b > 0), a_l ∈ ℝ^n a trainable per-coordinate step (init a = 1), F_l(h) = W_b φ(W_a h) an MLP branch with W_a, W_b ~ N(0, 1/n) i.i.d. at init. The engine's α = ½ rules: per-block own changes δ_F ~ n η_W, a coherent own channel, lrs η_a ~ L^{α−1}, η_W ~ L^{α−1}/n at α = ½, Adam ε matched to the gradient size c/n. Training: a fixed number t of Adam (or SGD) steps.

The engine's stated clause (to be replaced by a theorem): along the interpolation of the t steps, init included, every stream tangent Jacobian D h_m / D h_l (l < m) has operator norm ≤ K, the block average of the inverse branch RMS is ≤ K and every pre-normalisation sum has RMS ≥ 1/K, with K independent of depth at each width and subpolynomial in width.

## Take as given (proved; quote, do not re-derive)
- **Moving frame at init.** The block law is O(n)-equivariant; with Q_{j+1} = R_j Q_j (R_j the minimal rotation from h_j to h_{j+1}) the frame maps Ã_j = Q_{j+1}ᵀ A_j Q_j on e_1^⊥ are i.i.d. with E Ã = λI, and E‖T_{L←0}‖_F² = (n − 1)(E|Ãe|²)^L, T_{m←l} = A_{m−1}⋯A_l the tangent maps.
- **Doob over intervals.** For independent integrable A_j with E A_j = λ1 ≠ 0 in a Banach algebra, f(l,m) = |λ|^{−(m−l)}‖A_{m−1}⋯A_l‖: E sup_{l≤m≤L} f(l,m)^p ≤ (p/(p−1))^{2p} E f(0,L)^p, p > 1.
- **Init result.** At init (stream ε = 0), E sup_{l<m} ‖T_{m←l}‖² is bounded uniformly in L at each fixed n ≥ 4 (constants numerical, not formal).
- **Depth limit of ordinary pre-norm residual stacks** under α = ½ / α = 1 rules (Depth-μP / CompleteP-type ODE and SDE limits) are known; quote standard results if you use them.

## Target
1. **Trained transport at fixed n, uniformly in L.** After t steps under the α = ½ rules (and, separately, α = 1), prove the stated clause: sup over l < m of ‖D h_m / D h_l‖ bounded in probability (or in L^p) uniformly in L at each fixed n, along the whole interpolation between init and step t; the branch RMS and pre-normalisation RMS bounds likewise. The obstacle: after training the blocks are no longer i.i.d. (they are coupled through the shared gradient signal), so the moving-frame i.i.d. structure is lost; a perturbative argument around init must control the coupling at order c = L^{−1/2} per block over L blocks. Give the exact mechanism (e.g. a martingale plus drift decomposition of log‖T‖, with the drift O(1) in total because each block's change is O(L^{−1/2}) and coherent changes add to O(1)), and the parametrisations for which it fails.
2. **Width.** The same with K subpolynomial (or bounded) in n, as n → ∞ jointly with L; at least for L → ∞ then n → ∞.
3. **Depth limit.** The limiting trained stream as L → ∞ at fixed steps (an ODE or SDE on the sphere), and whether the α = ½ rules give a Θ(1), lr-linear response of the output in that limit (the engine's maximal-update desideratum).
4. **Sign-step width limit.** Adam's update is close to a sign step; sign and a ReLU mask are not pseudo-Lipschitz. Give a width limit for one sign step of this block (or the hypothesis under which the standard TP limit extends).

Beyond these: attention branches in place of MLPs, with the sequence length T fixed.
