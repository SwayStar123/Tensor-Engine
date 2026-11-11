I need the exponent of the trained memory sum of a gated linear recurrence under a loss averaged over positions, after K fixed steps, as the sequence length T grows with the width d. A scaling engine reads the trained read as "aligned" (a coherent sum over T positions); an earlier answer proved the fixed-rank averaged-loss SGD limit (exact finite-dimensional state) and, separately, the diffuse terminal-scalar-loss limit (the init scale persists for K steps); the diffuse averaged-loss case is open. The engine needs which one, as a function of the input geometry. It will be formalised in Lean 4 + Mathlib.

Give the complete result with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with named lemmas, explicit hypotheses and constants. If the target is false, give the counterexample and the strongest true replacement.

## Setting
No erasure: S_t = α S_{t−1} + β k_t v_tᵀ, o_t = S_tᵀ q_t, q = W_q x, k = W_k x, v = W_v x, Gaussian N(0, σ²/d) init, n, m ∝ d, one head, α fixed in (0, 1] (memory M = min(T, 1/(1−α))). Inputs either iid uniform on the radius-√d sphere, or x_s = A z_s with z_s in a fixed ℝ^r. Loss L = T^{-1} Σ_t ℓ(u_tᵀ o_t) with fixed unit probes u_t and smooth ℓ, |ℓ'| = Θ(1). K fixed steps of SGD (lr η_p per block) or Adam (ε stated), W_q, W_k, W_v trained.

## Take as given (proved; quote, do not re-derive)
- Init read: E o_j² = nσ_q²β²σ_k²σ_v² wᵀ(C∘C)w; for iid spherical inputs E wᵀ(C∘C)w = (1 − 1/d)H_2 + H_1²/d; E C_sr² = 1/d for s ≠ r on the sphere; for rank-r inputs wᵀ(C∘C)w ≥ H_1²/r.
- Position-averaged gradients can cancel exactly (signs (+,−,−,+) at a degenerate data law); one SGD step need not make scores coherent (contribution covariance I + ((c² − 2c)/T)𝟙𝟙ᵀ).
- Non-cancellation certificates (P48's answer, referee-verified): a sum's second moment is bounded below by a projection (cone) or finite-Gram certificate; an expectation-level or scalar-marginal condition does not suffice (a shared Rademacher factor cancels the sum with probability 1/2 at every width). Its assembled theorem is not accepted.
- Terminal-loss joint limit with q, k, v trained by SGD (diffuse inputs), and Adam's first-step susceptibility.

## Target
For each block p ∈ {q, k, v}: the exponent (in d and T) of the first-step and the K-th-step change of the read, δo_t, under the maximal-update learning rate, in the regimes T ≪ d, T ≍ d, T ≫ d, for both input classes. Decide per block whether δo is a coherent sum over the M positions (∝ M), a CLT sum (∝ M^{1/2}), or the shared-projection term (∝ M d^{-1/2}), and prove which; state the non-cancellation hypothesis needed (on the data law) as such a certificate for the memory sum. Then the learning-rate exponents that make δo = Θ(1).
