# F200-V13 preregistration: context length T (written before any measurement)

Model: pre-norm causal LM, width 64, 2 blocks, 1 head, ReLU MLP, learned positional table (main) or RoPE on
queries/keys with no table (control). Data: Markov chain next = cur + k mod V, k in {1,2,3} w.p. (.5,.3,.2),
stationary law uniform, so pi := sum_i p_i^2 = 1/V (my reading of "per-token novelty": the unigram collision
probability). V in {16, 64}. T in {8,...,1024} (powers of 2), batch 4, mean-per-token cross-entropy, at init,
seeds 0,1,2 (init and data). Slopes are least-squares in log2 T, mean over seeds, +- seed sd.

Per linear map W (inputs x_u, cotangents g_u of the mean loss, u over the T uses of one sequence), per sequence:
- P_x = T sum|x_u|^2 / |sum x_u|^2, P_g likewise, P_joint = T sum_u |g_u|^2|x_u|^2 / |sum_u g_u x_u^T|_F^2
  (coherence counts; exponents beta_x, beta_g, beta_joint are their slopes in T).
- N_part = (sum w_u)^2 / sum w_u^2, w_u = |g_u|^2 |x_u|^2 (uses carrying the gradient).
- sign-step response: RMS in-batch logit change of theta_W -= eta sign(G_W), eta = 1e-4; its slope is minus the
  lr exponent a scale-invariant optimizer needs in T.

Predictions and pass bands:
1. lr exponent: |slope of the sign-step response| <= 0.10 on T >= 4/pi, for every parameter, both V; and the slope
   on T <= 1/pi is visibly nonzero for at least the position-wise maps (else the saturation is untested).
2. a. position-wise maps (MLP in/out, readout, O): |beta_joint - min(1, beta_g + beta_x)| <= 0.15, full T range.
   b. causal value map: N_part slope <= 0.15 (T^0 up to logs); position-wise maps: N_part slope >= 0.85.
   c. positional table: RMS gradient per used row has slope -1 +- 0.15.
3. Prefix sum-pool |sum_{u<=N} h_u| at T = 1024, N in {8,...,1024}: slope 1/2 +- 0.1 for the per-sequence centred
   post-ReLU MLP hidden activation and for the centred embedding on N <= 1/pi; slope 1 +- 0.1 for the raw post-ReLU
   activation (shared mean). The raw embedding (collisions, no mean) is reported, expected to cross 1/2 -> 1 near 1/pi.
Control (RoPE): verdicts 1-2b on non-query/key maps unchanged within the same bands; query/key maps reported.

A band missed on any (parameter, V) is a miss for that prediction, reported as such. No band is changed after the run.
Also reported: the engine's current reading of the T axis (code reading and one derivation with seq declared).
