# kappa enclosure gap 1: a confidence bound for the mean of the sampled increment functional Z

**Status: PROVED and refereed** (`results/pro_answers/kappa_enclosure_gap_1-claude.md`; referee verdict in
`results/pro_answers/kappa_limit_direct_referee.d/gaps/referee/verdict.md`). Not for the hard-maths queue.

Please give complete proofs or explicit counterexamples. Label each part PROVED, REFUTED (with the counterexample), or
OPEN (with what you could show). State every extra hypothesis you need. Keep each statement finite-dimensional and
explicit so that it can be formalised in Lean 4 / Mathlib.

## Why it is needed

Theorem 1's attention step uses z = E_{C^} Z (times the coverage factor of A3(b)). E_{C^} Z is not known; it is
estimated from N_J i.i.d. samples. Z is nonnegative but unbounded (the factors 1/|q|, 1/|k| blow up as a chi^2_64
variable approaches 0), so neither Hoeffding nor Maurer–Pontil applies directly. The reference run used mean + 3
standard errors over 100 samples, which is not a theorem.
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

## Claim to prove or refute

Let G = {|q_{h,t}|^2 >= 16 and |k_t|^2 >= 16 for all heads h and positions t} (the 320 chi^2_64 norms).

**Lemma G1.** For every correlation matrix C^, radii e with rho = max|e| and every entry (u, v):
(a) (pathwise, on G) 0 <= Z_uv(e; X, C^) <= B(rho) with B explicit (proved: 26 rho + 56 rho^2 for C^ PSD,
    58 rho + 56 rho^2 without; the swarm's "about 37 rho (1 + rho)" holds only for rho <= 11/19;
    derive the constant from the definition of Z and the pathwise facts sum_s A_us = 1, |k~| = |q~| = 8,
    |P_x y| <= |y|, |g_ua| <= 8/|k_a|, sum_s |D_us| <= 8/|q_u|);
(b) (moments) E_{C^}[Z_uv^2] <= M2(rho) with M2 explicit, using E[(64/chi^2_64)^p] = 32^p Gamma(32 - p)/Gamma(32) for
    p < 32 and Holder over the finitely many factors;
(c) P(G^c) <= 320 * P(chi^2_64 < 16), and give that number to 3 digits;
(d) consequently, for N i.i.d. samples Z^(1..N) and delta in (0, 1), with probability at least 1 - delta,

        E_{C^} Z_uv <= mean_i Z^(i)_uv 1_G(X^(i)) + sqrt(2 V_N ln(2/delta) / N) + 7 B(rho) ln(2/delta) / (3 (N - 1))
                       + sqrt(M2(rho) P(G^c)),

    V_N the sample variance of Z 1_G (Maurer–Pontil 2009, Theorem 4, which is one-sided at ln(2/delta)), and the same bound holds simultaneously for all
    2080 entries (u <= v) with delta replaced by delta / 2080.
(e) State N_J such that the Bernstein range term is at most 5% of rho at delta = 1e-3 / 2e4 per entry.
