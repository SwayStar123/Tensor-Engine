I need the width and sequence-length scaling theory for linear recurrences along the sequence whose memory is marginal (transition gain → 1), as in linear attention, DeltaNet, Gated DeltaNet, Mamba-2 and RetNet. It decides which initialisation, multiplier and learning-rate exponents a scaling engine should derive for them along width d and sequence length T, instead of taking the memory length as a given. It will be formalised in Lean 4 + Mathlib.

Give the complete end-goal result with full proofs. Label every claim **proved**, **heuristic** or **numerical**, and use named lemmas with explicit hypotheses. If the target is false, give the counterexample and the strongest true replacement. Then go further: generalise, harden, or state the most valuable next result.

## Setting
Per head, keys and queries in ℝ^n (n = d_k ∝ d), values in ℝ^m (m ∝ d):
  S_t = A_t S_{t−1} + β_t k_t v_tᵀ,   A_t x = α_t ⊙ x − e β_t k_t (k_tᵀ(α_t ⊙ x)),   o_t = S_tᵀ q_t,
α_t ∈ [0,1]^n the decay (scalar or per channel, possibly data-dependent: α_t = exp(−softplus(·)·a) as in Mamba-2 / GLA), β_t > 0 the write strength, e ∈ {0,1} the erasure switch (e = 1 delta rule, e = 0 gated linear attention); q_t, k_t, v_t, α_t, β_t are linear maps (and fixed nonlinearities, e.g. a key normalisation) of the stream x_t ∈ ℝ^d. The marginal regime: 1 − α_t → 0 (with T), or α ≡ 1 (no decay), so the effective memory 1/(1 − α) is comparable to or larger than T. Training: a fixed number of SGD or Adam steps in a maximal-update parametrisation; the scaling axes are width d and sequence length T (jointly or separately), with the head count fixed.

## Take as given (proved; quote, do not re-derive)
- Unrolling: o_t[j] = Σ_{s≤t} β_s (q_tᵀ Φ(t,s) k_s) v_s[j], Φ(t,s) = A_t ⋯ A_{s+1}.
- Contraction: ‖(I − eβkkᵀ)y‖² = ‖y‖² − eβ(2 − eβ‖k‖²)(kᵀy)², so the transition is a contraction iff 0 ≤ eβ‖k‖² ≤ 2 (times max α).
- State bound: ‖A_t‖ ≤ a, ‖w_t‖ ≤ b give ‖S_t‖ ≤ b/(1 − a), and ≤ b t without decay.
- Readout moment: at initialisation, with pairwise uncorrelated scores (random signs), E[(Σ_s a_s v_s)²] = Σ_s v_s² E[a_s²] (CLT over positions); aligned (trained) scores add coherently (T times a term).
- The NETSOR⊤ master theorem and its training versions (fixed T, d → ∞).

## Target
1. **Memory as a derived scale.** For each regime — (a) fixed decay bounded away from 1; (b) 1 − α ≍ T^{−κ}, κ ∈ (0, 1]; (c) no decay with erasure (DeltaNet, e = 1, β‖k‖² ∈ (0, 2)); (d) no decay without erasure (plain causal linear attention); (e) data-dependent decay whose gate is trained — derive the RMS of the state S_t and of the read o_t at initialisation as functions of d and T (exact leading constants where possible), and the correlation structure across positions they rest on. For (c) the erasure is a random projection-like contraction: what is the effective memory of Φ(t,s) for random keys of dimension n, as n and t − s grow (e.g. ‖Φ(t,s)‖ and E‖Φ(t,s)k‖² with k uniform on a sphere)? Is it n-dependent (memory ∝ n/β?) and how does that interact with width scaling?
2. **Maximal update along width and length.** The exponents (in d and T) of the multipliers / initial scales of q, k, v, β, the decay logits, and the learning rates (SGD and Adam, with ε) such that every parameter's update moves the read by Θ(1) and the read stays Θ(1) at init, in each regime. Which updates are aligned across positions (coherent sums of T terms) and which are CLT sums, and how does the answer change after one step (the first step's gradient correlates the scores across positions)?
3. **Gain-1 sensitivity.** In regime (e), a trained decay gate can drive α_t → 1; a Θ(1) change of the decay logit then changes the memory by a factor that grows with T. Give the lr exponent for the decay parameters that keeps the read's change Θ(1) uniformly in T, and prove whether a T-free choice exists.
4. **Limit.** A joint limit (d → ∞ with T fixed, then T → ∞; and jointly with T = T(d)) of the trained read at fixed steps, in the regime(s) where it exists; say where the limits do not commute.

Beyond these: the same questions for nonlinear gated recurrences (LSTM / GRU) whose forget gate saturates at 1.
