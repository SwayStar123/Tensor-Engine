# kappa enclosure gap 2: tube coverage of the sampled attention bound at second order

Please give complete proofs or explicit counterexamples. Label each part PROVED, REFUTED (with the counterexample), or
OPEN (with what you could show). State every extra hypothesis you need. Keep each statement finite-dimensional and
explicit so that it can be formalised in Lean 4 / Mathlib.

## Why it is needed

Tensor Engine's arm (d) needs kappa = E[b]/E[a] of per-parameter first-step means in the width limit. For dense
Llama's forward-only roles the limit is a deterministic kernel recursion (below), evaluated by sampling with a
proved enclosure (Theorem 1). Its attention step needs a bound z on |Att(C') - Att(C^)| over a box of correlation
matrices around the computed C^. The available bound (Lemma A3) samples a nonnegative functional Z at C^ and moves
it to the rest of the box by a chi-square change of measure, a factor 1 + theta with
theta^2 = exp(160 alpha^2/(1 - alpha^2)) - 1, alpha = |e|_F / lambda_min(C^) < 1 (so lambda_min(C^) > 0), with an upper confidence bound for E_{C^} Z^2. In the reference run theta = 0.41,
0.94, 3.43 over three layers and the factor feeds itself; theta <= 0.1 needs about 4e7 Monte Carlo groups for the
universal within-row block. This does not block correctness (the chi-square route is valid) but it sets the cost.
A linear-in-e coverage would cut it by orders of magnitude.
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

**Lemma G2 (second-order a-posteriori coverage).** There is an explicit nonnegative functional Z2_uv(e; X, C), built
from first and second derivatives of the softmax weights A_h in the 320 Gaussian copies (as J is built from first
derivatives), with all moments of order below 16 finite under N(0, C) for every correlation matrix C with
lambda_min(C) > 0, such that for every correlation matrix C' with |C' - C^| <= e entrywise and every s in [0, 1],

    E_{C_s} Z_uv(e; X, C^)  <=  E_{C^} Z_uv(e; X, C^) + E_{C^} Z2_uv(e; X, C^) + theta(alpha) sqrt(E_{C^} Z2_uv^2),

with Z2 homogeneous of degree 2 in e (so the change-of-measure factor theta multiplies a second-order term only).
Give Z2 explicitly (a finite sum over heads and positions of products of A, g, D-type factors and entries of e and
C), prove the inequality, and give a pathwise bound for Z2 on the event {all |q_{h,t}|^2, |k_t|^2 >= 16} of the form
c2 * max|e|^2 * (1 + max|e|) with c2 explicit.

Remarks you may use: Z is a finite sum of products of |.|-brackets; |.| is Lipschitz, so E_{C_s} Z is differentiable
in s almost everywhere only after an argument: you may replace each |x| by the smooth majorant sqrt(x^2 + tau^2)
(tau -> 0 at the end) if that helps, provided the final inequality holds for Z itself. The derivative of a Gaussian
expectation in its covariance is Price's formula: d/ds E_{C_s} f(X) = (1/2) sum over copies and position pairs
(C' - C^)_ab E[d^2 f / dx_a dx_b], valid for f of polynomial growth with weak second derivatives; the inverse norms
1/|q|, 1/|k| have finite moments of order < 64 under chi^2_64.

## What would also settle it

A proof that no such Z2 with finite second moment exists (for instance because the second derivatives of the
softmax-of-normalised-scores map have a non-integrable singularity at |k_a| -> 0 of the order the bound needs),
with the smallest moment order that fails.
