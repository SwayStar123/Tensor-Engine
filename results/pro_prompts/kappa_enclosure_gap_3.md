# kappa enclosure gap 3: rigorous arithmetic of the limit-direct enclosure

**Status: PROVED and refereed** (`results/pro_answers/kappa_enclosure_gap_3-claude.md`; referee verdict in
`results/pro_answers/kappa_limit_direct_referee.d/gaps/referee/verdict.md`). Not for the hard-maths queue.

Please give complete proofs or explicit counterexamples. Label each part PROVED, REFUTED (with the counterexample), or
OPEN (with what you could show). State every extra hypothesis you need. Keep each statement finite-dimensional and
explicit so that it can be formalised in Lean 4 / Mathlib.

## Why it is needed

Theorem 1 holds in exact arithmetic for the eps-free recursion. The reference run used floating point without
outward rounding, Gauss–Hermite values of a_k^2 and E silu^2 without an enclosure, float32 Gaussian draws, and
dropped the stream RMSNorm's eps (1.19e-7, the float32 machine epsilon, added to the mean square) and the QK
RMSNorm's eps. Each must become a stated, proved widening of the computed box.
## Setting (self-contained)

T = 64 token positions in two rows (step row S = positions 0..31, held-out row H = 32..63). An id pattern ι fixes
K_0 = [ι_a = ι_b] (64 x 64, 0/1). The dense Llama width limit of the stream Gram is the deterministic recursion, on
symmetric matrices with positive diagonal (l = 0..3 blocks):

    N(K)_ab = K_ab / sqrt(K_aa K_bb)                                       (stream RMSNorm, eps dropped)
    K_(2l+1) = K_(2l) + Att(N(K_(2l))),   K_(2l+2) = K_(2l+1) + G(N(K_(2l+1))),   K~ = N(K_8).

G(C)_ab = g(C_ab), g(c) = sum_{k>=0} a_k^2 c^(k+1), a_k = E[silu(Z) He_k(Z)] / sqrt(k!) (normalised Hermite coefficients
of silu, Z ~ N(0, 1)), sum_k a_k^2 = E silu(Z)^2.

Att(C) = E_C F(X; C), F(X; M) = (1/4) sum_{h=1..4} A_h(X) M A_h(X)^T. X = (q_1, .., q_4, k): for each of the 5
roles and each of the 64 head channels an independent vector over the 64 positions with law N(0, C), so X is R = 320
i.i.d. copies of N(0, C) (q_{h,t}, k_t in R^64 are position t's channel vectors; |q_{h,t}|^2, |k_t|^2 ~ chi^2_64
because C_tt = 1). A_h is block-diagonal over the two
rows: within a row, A_h[u, s] = softmax_{s <= u}( <q~_{h,u}, k~_s> / 8 ) with q~ = R_u q / |q| * 8 and
k~ = R_s k / |k| * 8 (QK RMSNorm to norm 8 = sqrt(64), then the RoPE rotation R_t of position t); A_h[u, s] = 0 for
s > u or s in the other row. (Values are integrated exactly: v is independent of (q, k), so E[A v v^T A^T | A] =
A C A^T.)

For a correlation matrix C let J(C)[δ] = d/ds Att(C + s δ) at s = 0 for symmetric δ with zero diagonal. The Price
(Gaussian integration by parts) form of J is

    J(C)[δ]_uv = E_C (1/4) sum_h { (A δ A^T)_uv
        + δ_uv sum_{s,s'} C_ss' <D_us, D_vs'>                                                 (u != v)
        + sum_{a != b} δ_ab A_ua A_vb m_uavb <g_ua, g_vb>
        + (1/2) sum_{a != b} δ_ab A_ua A_ub (2 (A C A^T)_uv - (C A^T)_av - (C A^T)_bv) <g_ua, g_ub>
        + the same with u and v exchanged },
    D_us = A_us P_{q_u} R_u^T (k~_s - sum_j A_uj k~_j) / |q_u|,   g_ua = P_{k_a} R_a^T q~_u / |k_a|,
    m_uavb = C_ab - (C A^T)_av - (A C)_ub + (A C A^T)_uv,

P_x the projection orthogonal to x, A = A_h, sums over positions of the row concerned.

**The sampled a-posteriori increment bound (Lemma A3, used as given).** For entrywise radii e (zero diagonal),
rho = max |e|, let Z_uv(e; X, C) be J's integrand with δ replaced by e, each bracket by its absolute value per head,
and the three C-dependent factors widened: |m| + 4 rho, |2(ACA^T) - ..| + 4 rho, |sum C <D, D>| + rho (sum_s |D_us|)
(sum_s' |D_vs'|). Then for every correlation matrix C' with |C' - C^| <= e entrywise,
|Att(C') - Att(C^)|_uv <= sup_{s in [0,1]} E_{C_s} Z_uv(e; X, C^), C_s = C^ + s (C' - C^).
(A3(b)) For each such C_s: E_{C_s} Z <= E_{C^} Z + theta sqrt(E_{C^} Z^2), theta^2 = exp(160 alpha^2 / (1 - alpha^2)) - 1,
alpha = |e|_F / lambda_min(C^) < 1.

**The computed recursion (Theorem 1, used as given).** Starting from K^_0 = K_0, E_0 = 0, each attention sublayer
adds the mean Att^ of N i.i.d. samples of F(X; C^) at C^ = N(K^) and grows the entrywise radius by z + r, where r is
an empirical-Bernstein (Maurer–Pontil) radius of the bounded summands (range W_uv(C^) = max of C^ over the causal
rectangle) and z is any valid bound of |Att(C') - Att(C^)| over the box C' in [N](K^, E). The SwiGLU sublayer is
evaluated by the series cut at M terms with slope majorant gamma(x) = sum (k+1) a_k^2 x^k and tail
t_M = E silu^2 - sum_{k<M} a_k^2. The final functional is interval-evaluated on K~'s box. The theorem: on an event
of probability >= 1 - 2 * 4 * 2080 delta' (Maurer–Pontil per side) less the failure probabilities of every other
sampled quantity (z, E Z^2, targets, strata), the true limit lies in the computed box.

## Claims to prove or refute

**Lemma G3a (SwiGLU coefficients).** Give verified enclosures [l_k, u_k] of a_k^2 for k < M and of E silu(Z)^2, and
an upper bound on the tail t_M = E silu^2 - sum_{k<M} a_k^2, by a method whose error is bounded in closed form
(e.g. Gauss–Hermite with the remainder f^(2n)(xi)/(2n)! * n! sqrt(pi)/2^n bounded via a bound on the derivatives of
x -> silu(x) He_k(x) e^{...} on the real line, or interval quadrature on [-L, L] plus a Gaussian tail bound outside).
State the resulting widening of the SwiGLU step of Theorem 1.

**Lemma G3b (norm eps).** With the stream normaliser N_eps(K)_ab = K_ab / sqrt((K_aa + eps)(K_bb + eps)) and the QK
normalisation q~ = q / sqrt(|q|^2/64 + eps') (and likewise k~), show
(i) |N_eps(K)_ab - N(K)_ab| <= |N(K)_ab| eps / min(K_aa, K_bb), so the eps-free recursion's box widened entrywise
    by this amount contains the true (eps) limit at each normaliser; K_aa >= 1 throughout;
(ii) |Att_eps'(C) - Att(C)|_uv <= w(eps') entrywise with w explicit (via the Lipschitz constant of softmax in the
    max norm of the scores and E[|q|^-2]-type moments), and w(1.19e-7) numerically.
(Which eps' the engine's QK norm uses is part of the input; take it as a parameter.)

**Lemma G3c (finite-precision sampling).** If each Gaussian draw is produced in IEEE double precision from a
generator assumed to give exact uniforms (state this assumption), the computed summand F^(X; C^) differs from
F(X; C^) by at most an explicit pathwise amount (proved: about (6.7/sqrt(lambda_min) + 1.2) 1e-10 under
hypotheses H1-H5 of the proof file, including an exact-uniform Box–Muller sampler, which is unrealisable and so stated; depending on the condition of the Cholesky
factor of C^ and the 1/|q|, 1/|k| factors), so that the empirical-Bernstein step remains valid after adding a
deterministic widening on G and the tail term of gap 1 off G. (float32 draws are then simply not used.)

**Lemma G3d (outward rounding).** The interval evaluation of the normaliser N (intersected with K >= 0, Lemma A0(a), where K^_ab - E_ab < 0; mixed-monotone for K_ab >= 0:
increasing in K_ab, decreasing in K_aa, K_bb) and of g on [c_lo, c_hi] (g increasing on [c*, 1], c* the root of g')
is exact at corners; give c* with a verified enclosure, and show that computing the corners in round-up /
round-down double arithmetic encloses the exact interval.
