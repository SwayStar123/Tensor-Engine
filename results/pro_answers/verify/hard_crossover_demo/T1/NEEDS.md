# T1: statistics of the real token law that `peff.py` reads

Notation: input token u (position p), target y (next token), unigram p_u, bigram q(y|u), N_u = count of u as an
input, N_uy = count of the pair. All "squared conditional" sums must use the unbiased estimate
q(y|u)^2 -> N_uy (N_uy - 1) / (N_u (N_u - 1)) (rows with N_u < 2 dropped, their mass reported).

## Required
1. `unigram.npy`: p (length V). [exists] Gives the power sums pi_k = sum p^k, k = 2, 3, 4, and the exact
   expected-ratio quadrature.
2. `beta.npy`: beta_u = sum_y q(y|u)^2 for every input token u (length V; NaN where N_u < 2), plus `N_u`.
   Scalars from it: b_k = sum_u p_u^k beta_u for k = 1, 2, 3.
   (stats.json already has b_1 = unb_sum_pv_q2 and b_2 = unb_sum_pv2_q2; b_3 is missing.)
   Used by: every matrix whose cotangent is a token-modulated read of the stream cotangent (w1, w3, w2, Q, K).
3. Head, per target row y (six length-V vectors, `head_A.npy` shape (3, V), `head_B.npy` shape (3, V)):
   A_k(y) = sum_u p_u^k q(y|u),  B_k(y) = sum_u p_u^k q(y|u)^2,  k = 1, 2, 3
   (A_1 is the target marginal). Used by the head's per-row P_eff (both readings).

## Useful (checks, not inputs of the closed forms)
4. In-batch realised sums at B = 1, 2, 4, 16, 64, 256 (S = 1024): sum c^2 / P^2, sum c^3 / (P sum c^2). [exists]
   They replace the multinomial moments when within-window burstiness matters (B <= 4).
5. Prefix collision rate (the causal-attention shared direction): for prefix lengths t in {16, 64, 256, 1024},
   E sum_v f_t(v)^2 with f_t the empirical token distribution of a window's first t tokens, and the cross-window
   value E sum_v f_b(v) f_b'(v) (should be pi_2).
6. Mean over rows y, weighted by A_1(y), of the per-row in-batch ratio
   sum_u c_u N_uy^2 / sum_u N_uy^2 / P at B = 1, 4, 256 (direct check of the head's target-weighted reading).
