# The score-value overlap of attention whose keys are rotated (rope) and RMS-normalised

Please give complete proofs or explicit counterexamples. Label each part PROVED, REFUTED (with the counterexample), or
OPEN (with what you could show). State every extra hypothesis you need. Keep each statement finite-dimensional and
explicit (sums over finite index sets, integrals against a stated law) so that it can be formalised in Lean 4 / Mathlib.

## Why it is needed

A scaling engine reads the mean term of an attention average o = sum_s w_s v_s at init through its score-value
overlap: the linearised output of softmax attention whose queries, keys and values are linear maps of ONE input h has
E[o_j^2] = sigma_v^2 (m + lambda A), A = tr S^2 for the weighted covariance S, and it reads the bound m + lambda P
(P = sum_{s,s'} w_s w_s' G_ss'^2, G the Gram of h / d across positions; m + lambda P <= (1 + 2 lambda)(m + lambda A),
`attention_score_scale_moment` (3), (4); gpt-6-pro p36 Theorem A). The decision (a verified decision procedure in the
engine's core) applies only where the scores are inner products of two plain maps of one normed input. Llama-style
attention has, per head, q = RMSNorm(W_q h_t) then rotated, k_s = RMSNorm(W_k h_s) then rotated by a per-position
orthogonal R_s (rope), so the decision covers it nowhere and the engine reads the aligned (coherent) upper bound,
stated as an unproved premise. Two theorems remove that premise: one for rotated keys, one for normalised ones.

## Setting (as in p36 Theorem A)

T positions, h_1..h_T in R^d fixed with |h_s|^2 = d. W_q, W_k in R^{n x d} independent, W_v in R^{m x d} independent
of (W_q, W_k); entry covariances E W_ia W_i'b = delta_ii' delta_ab sigma^2 / d (rows i.i.d.), E W_k = 0; Gaussian
entries where stated. Row t0 queried, weights w = softmax(s0) over the keys, back-propagated score perturbation
z_s = c q . k_s, linearised output o = sum_s w_s (z_s - zbar) v_s, v_s = W_v h_s, zbar = sum w z.
Baseline (proved): q = W_q h_t0, k_s = W_k h_s gives E o_j^2 = sigma_v^2 (m + c^2 n sigma_q^2 sigma_k^2 G_t0t0 linCoef(h, w)),
and (m + lam P) / (1 + 2 lam) <= m + lam A <= m + lam P for lam >= 0, w >= 0, sum w = 1.

## Part 1: rotated keys (rope)

Let R_1..R_T be fixed orthogonal n x n matrices (block-diagonal 2 x 2 rotations by angles theta_f s, f = 1..n/2) and
q = R_t0 W_q h_t0, k_s = R_s W_k h_s (v unrotated). Put rho_ss' = tr(R_s^T R_s') / n (unit diagonal, PSD, a Gram of
vec(R_s)/sqrt n; for rope rho_ss' = mean_f cos(theta_f (s - s')), which can be negative).

1. PROVED or REFUTED: R_t0 W_q has W_q's law (entry covariance invariant under orthogonal row mixing), and
   E[k_s . k_s'] = (sigma_k^2 / d) tr(R_s^T R_s') h_s . h_s' = sigma_k^2 n G_ss' rho_ss' (G = h h^T / d). Hence
   E o_j^2 = sigma_v^2 (m + lam A_rot), A_rot a bilinear form in G and the Hadamard product G o rho (one Gram from v,
   one from k). Give A_rot explicitly (the analogue of `linCoef`).
2. The upper side: is A_rot <= P = w^T (G o G) w, with equality at rho = 1? (G o rho is a Gram of h_s (x) vec(R_s)/sqrt n,
   unit-diagonal like G; the mixed form w^T (G o (G o rho)) w is not of the form (4) is proved for.) If it holds,
   prove (m + lam P)/(1 + 2 lam) <= m + lam A_rot <= m + lam P. If it fails, give the best valid bound in terms of
   P and rho (for example with |rho_ss'| <= 1, or rho_ss' = 0 off the diagonal: the extreme case).
3. The lower side (what the engine reads as attained): with rho_ss' -> 0 for s != s' (rope at generic frequencies far
   apart) A_rot -> the diagonal part. State the exact two-sided bound of m + lam A_rot in terms of m, P and the
   diagonal mass sum_s w_s^2, and when the overlap read (exponent of P^1/2) is attained, when only P_diag.
4. What the engine would read: the exponent of P^1/2 for the Gram of h across positions as today (an upper bound),
   or a smaller one. State the exponent rule per input law (lookup rows with collision chance pi, dense inputs).

## Part 2: RMS-normalised queries and keys (qk-norm)

q = sqrt(n) q0 / sqrt(|q0|^2 + n eps), q0 = W_q h_t0; k_s likewise from k0_s = W_k h_s, Gaussian entries, with rope
optionally composed (Part 1).

5. PROVED or REFUTED: q is uniform on a centred sphere (eps = 0), E q q^T = I, so the query side stays a
   second-moment statement. For the keys, by left-orthogonal invariance of Gaussian W_k, E[k_s k_s'^T] = g(r_ss') I_n
   with r the cosine of h_s and h_s'; give g exactly (a Gauss hypergeometric function of r and n for eps = 0) and
   with eps > 0.
6. g is positive definite on the sphere: g(r) = sum_j c_j r^j with c_j >= 0 (Schoenberg); give the c_j and the
   bound g(r) <= r-order. Hence the Gram of normalised keys is a PSD Hadamard-power series of G, with unit diagonal at
   eps = 0.
7. Head-dim asymptotics n -> infinity at fixed h: g(r) = r + O(1/n)? State the error, uniform in r, and the
   resulting E o_j^2 = sigma_v^2 (m + lam A_norm), A_norm = A with G replaced by g(G) in the k factor.
8. The inequality A_norm <= P-type bound and its lower side as in 2-3, for the normalised (and rotated) case; the
   eps > 0 floor changes: how does the unit-diagonal fail and what is the overlap read then?
9. Non-Gaussian W_k (only second moments given) cannot give 6-8: confirm, or give the weaker statement that needs only
   rotation-invariant entries.

## What to return

For each of Parts 1-2: the exact moment formula, the bound (4)-analogue with its hypotheses, the exponent the engine
should read (an upper bound) and whether an attained lower side holds, each with the extra assumptions it needs
(Gaussian maps, bounded scores for the remainder as in `attention_exact_moment_le`, head-dim growth).
