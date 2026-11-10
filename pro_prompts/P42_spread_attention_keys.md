# Spread attention over a growing number of keys after a fixed number of training steps

Please give complete proofs or explicit counterexamples. Label each part PROVED, REFUTED (with the counterexample), or
OPEN (with what you could show). State every extra hypothesis you need, in particular every hypothesis on the data
(the token Gram matrix below), and say whether it is necessary.

## Setting

**Network** (the repository's `Programs.AttnNet`, with the number of positions S now growing). Width n, positions
p, q ∈ {0, …, S − 1} with S = S_n → ∞ and S_n ≤ n^γ for a fixed γ > 0, a fixed number T of training steps.

- Tokens (frozen, not trained): H_0, …, H_{S−1} ∈ ℝ^n, deterministic, with Gram (1/n)⟨H_p, H_q⟩ = C_pq (C an S × S
  positive semidefinite matrix with C_pp = 1). Because the weights below are Gaussian and rotation invariant, only C
  matters.
- Weights: W_Q, W_K, W_V, W_O ∈ ℝ^{n × n} and a readout v ∈ ℝ^n, all entries iid N(0, 1) at initialisation.
- Forward: Q_p = n^{−1/2} W_Q H_p (K_p, V_p alike); scores s_pq = (1/n)⟨Q_p, K_q⟩ (the μP 1/d scaling, the engine's
  derived score multiplier); causal softmax P_pq = e^{s_pq} / Σ_{q′≤p} e^{s_pq′} for q ≤ p, 0 for q > p;
  A_p = Σ_q P_pq V_q; Y_p = n^{−1/2} W_O A_p; output f_p = (1/n)⟨v, Y_p⟩.
- Loss L = (1/S) Σ_p ℓ_p(f_p), each ℓ_p′ Lipschitz with |ℓ_p′(0)| ≤ 1 (e.g. squared loss with bounded targets).
- Training: T steps of SGD on (W_Q, W_K, W_V, W_O, v), learning rate η n S^β on each (η > 0 fixed; β ∈ ℝ the exponent
  along S, determined in question 1). Denote by s^t_pq, P^t_pq the scores and weights after t steps.

**Spread attention.** For a query row p define K_eff(p) = 1/Σ_q (P_pq)² and the score range
Δ_p = max_{q,q′≤p} |s_pq − s_pq′|. Every weight in row p lies in [e^{−Δ_p}/(p + 1), e^{Δ_p}/(p + 1)], and
K_eff(p) ≥ (p + 1) e^{−2Δ_p}. The engine reads weights ~1/keys and K_eff = Θ(keys) for every row, i.e. it needs
Δ_p = O(1) uniformly in S (or, weaker, K_eff(p) ≥ c(p + 1) and max_q P_pq ≤ (p + 1)^{−1+o(1)}).

## Given results (you may use them)

- **Fixed-S limit (Lean, `attention_t_steps_limit`, `attention_limit`).** For fixed S, T and the sum loss Σ_p ℓ_p with
  learning rate η n, every executed score s^t_pq, weight P^t_pq, output and the backward signal at P converge in
  probability as n → ∞ to deterministic limits s*^t_pq (functions of C, η, the ℓ_p and t); no rate.
- **Init (Lean, `attention_init_uniform`).** The limit scores at step 0 are 0, so limit attention at init is exactly
  uniform over the causal window (K_eff = p + 1).
- **Two steps, closed form (Lean, `attention_step2_tokens`, squared loss, sum loss).** The step-1 limit scores are 0
  (the first-step score gradient is a contraction of independent Gaussians), and the limit scores after two steps are
  s*² = −2η C dS_1 C with dS_1 = P(dP_1 − Σ dP_1 P), P the causal uniform window and dP_1 the limit gradient at the
  attention weights at the second step (explicit in C, η and the targets).
- **Ż structure.** In the trained network ΔQ_p depends on W_K through backpropagation (the gradient of W_Q is
  Σ_{p,q} (∂L/∂s_pq) K_q H_pᵀ / n^{3/2}), so ΔQ_p · K_q contains a coherent diagonal term (q′ = q in the sum) beside
  incoherent cross terms; the Tensor Programs limit accounts for it through the Ż terms of the transposed uses.

## Questions

1. **Learning-rate exponent along S.** Determine β* such that, for C in a class you state (at least C = I, and
   C = (1 − ρ)I + ρ 11ᵀ with ρ ∈ [0, 1)), the typical limit score change after two steps, (1/S²) Σ_{q≤p} (s*²_pq)², is
   Θ(1) as S → ∞. If the answer depends on C, say how.

2. **Uniform convergence (the hard premise).** At β = β*, prove that max_{t≤T} max_{q≤p<S} |s^t_pq − s*^t_pq| → 0 in
   probability as n → ∞ with S ≤ n^γ, where s*^t is the fixed-S limit (for each S). This needs tail bounds for the
   score fluctuations uniform over S² pairs: show that conditionally on the query-side quantities, the fluctuations of
   s^t_pq over keys q are sub-Gaussian (or sub-exponential) with variance proxy O(polylog(n)/n), including the
   Ż-type correction from ΔQ_p's dependence on W_K. Give the largest γ for which your argument works. If the claim is
   false for some γ, give the counterexample.

3. **Range of the limit scores.** Bound max_p Δ*_p (the range of s*^t over keys) for t ≤ T uniformly in S, under
   hypotheses on C of the form: bounded row sums max_p Σ_q |C_pq| ≤ M; or equicorrelation C = (1 − ρ)I + ρ 11ᵀ; or
   C the Gram of S tokens drawn iid from a fixed vocabulary with fixed embedding (repeated tokens). We suspect that
   with strongly correlated tokens and the causal mask, column sums of dS_1 enter s*² and can grow like log S, which
   would make Δ*_p ~ log S and max_q P_pq ≥ S^{−1+c}: decide whether this happens (PROVED or REFUTED, with the exact
   growth), and for which class of C the range is O(1).

4. **Conclusion.** Combine 2 and 3 into the theorem the engine needs: under your data hypotheses, with probability
   → 1, for every t ≤ T and every row p ≥ p_0, K_eff^t(p) ≥ c(p + 1) and max_q P^t_pq ≤ C′/(p + 1) (or with an explicit
   (p + 1)^{o(1)} loss). State which of the two conclusions survives under which hypothesis.

5. **(Optional) Standard 1/√d scaling.** With scores n^{−1/2}⟨Q_p, K_q⟩ (unit-scaling or standard parameterisation),
   the init scores are O(1) and Gaussian over keys. Show K_eff(p) = Θ(p + 1) w.h.p. at init (a law of large numbers for
   Σ e^{s} and Σ e^{2s}) while max_q P_pq is (p + 1)^{−1+o(1)}, not O(1/(p + 1)); and say whether this persists for
   t ≤ T.

## What it discharges

- **Engine assumption** (`tensor_engine/assumptions.py`): `SPREAD_ATTENTION` ("spread attention": K_eff = Θ(keys),
  weights ~1/keys, softmax derivative exponent v − keys), along the non-duration axes (width, keys) for a fixed number
  of steps; its data hypotheses become either derived from the graph (the sink clause) or an irreducible statement
  about the token Gram, stated in one line. Heads are a separate problem (P43).
- **Shipped rule / claim tied:** `softmax_uniform_init` (its spread-attention clause: scores of range ≤ 2M give weights
  in [e^{−2M}/K, e^{2M}/K]), the softmax / attend / sink-softmax primitives' forward and derivative readings, and
  `softmax_derivative`. Builds on `attention_t_steps_limit`, `attention_init_uniform`, `attention_step2_tokens`.
- **Reach:** spread attention 119 models.
