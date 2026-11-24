# limit_direct: limit-direct evaluation of the forward-only means as a first-order certificate

Piece `limit_direct` of HARD_kappa_certificate. Checkout `36fae2e`. Scripts and logs:
`results/pro_answers/HARD_kappa_certificate.d/limit_direct/` (`ld.py`, `run_pattern.py`, `check_price.py`,
`mono_check.py`, `constants.py`, `strata.py`; logs in `runs/`). Builds on `S/out/forward_dense.md` (Theorems R, L, Z,
Props. O, N), `S/out/forward_hybrid.md`, `S/out/abstract.md` C.2, `S/out/map.md`.
Labels: **proved** (proof here or a named classical fact), **numerical** (floating-point Monte Carlo or quadrature;
never a constant of a proved bound), **heuristic**. Units: Λ = 1 (`out.weight`), η = 1 (`norm.weight`).

**Init law of every number here (orchestrator's note, map F3).** Dense numbers are for master's limit law, the one
`tp.kappa` evaluates: `tok.weight` N(0, 1), every hidden matrix N(0, 1/fan_in), gains 1 (dense has no `decay_bias`).
They are not the trained proxy's (hidden variance 1/(3 fan_in)); the theorems below do not depend on that choice,
the numbers do (attention branch scaled by 1/9, a different SwiGLU series). The hybrid numbers I quote from
`forward_hybrid` (Λ_{t,j}, sd of Ψ, the 0.041 cross kernel) were computed with `decay_bias` = -4 constant, which is
neither master's limit law (`decay_bias` ~ N(0, 1)) nor exactly the trained one; the hybrid constants derived here
(boundedness, row counts, total-variation factors, strata) are law-free.

## Results

| # | statement | label |
|---|---|---|
| L1 | Certificate theorem (Thm 1): a computed recursion with entrywise radii E_k >= \|K^_k - K_k^∞\|, updated by interval evaluation of the normaliser and of the SwiGLU series, an empirical-Bernstein radius of bounded attention summands and any valid bound Λ_att of the attention kernel's increment on the tube, encloses X_∞ on each id pattern; pattern and target errors add. | proved |
| L2 | Structure (Lemma A0): K^∞ >= 0 entrywise; the within-row blocks obey their own recursion (one universal 32 x 32 sequence for rows without repeats); the cross block vanishes outside [p, 31] x [q, 31]; an attention summand entry lies in [0, max of C over its causal rectangle]; the explicit part of the attention kernel is max-norm nonexpansive. | proved |
| L3 | Price form of the attention kernel's derivative (Lemma A1): explicit part plus a law part with three terms (q rows: one input entry per output entry; k rows: cross-factor and same-factor); agrees with a finite difference to Monte Carlo noise. | proved; check numerical |
| L4 | Global closed-form constants (Lemma A2): max -> max Lipschitz constant <= 15.55 within a row block, <= 1 + 4.41 M_max for the cross block (8.79 within on the nonnegative cone). No tube condition. | proved |
| L5 | With L4 the certificate is vacuous at any feasible sample size: radius 0.61 against a centre 2.25e-3 at N = 4e5 groups per layer; 1% needs N = 3e14 per layer (4.33%: 1.6e13). The within-row law part dominates (14.55 of the 15.55); the true law part is about 8% of the explicit part. | numerical (run), constants proved |
| L6 | Sampled a-posteriori bound (Lemma A3): the increment is bounded by E[Z(e)], Z an explicit nonnegative functional of one KV-group block, linear in the input radii e; sound on the tube with a chi-square law-coverage factor. It gives law / explicit = 7-15%, i.e. an effective constant 1.08-1.15 instead of 15.55. | bound proved; values numerical |
| L7 | One conditional mean carried through: E[a_out \| pattern (15, 0)], targets integrated, = 2.249e-3 with propagated radius 5.8e-5 (2.6%) and target-integration radius 5.0e-5 (2.2%) at N = 4e5 groups per layer (20 min, one contended thread); an independent rerun with the law coverage of A3(b): 2.252e-3 ± 1.61e-4 (7.1%; 4.9% with exact targets). Not theorem-grade: three listed gaps (§6). | numerical inputs in a proved framework |
| L8 | Total-variation / chi-square coupling: rigorous, eps-free, but max -> max constants 405/λ_min (dense), 727/λ_min (delta mixer): unusable as the first-order constant (N >= 1e13), exactly right as the second-order tube coverage of L6. | proved |
| L9 | The attention kernel is not entrywise monotone (law part of fixed sign nowhere; counterexample at 10 se). SwiGLU is monotone on [-0.088, 1], the normaliser is mixed-monotone, the explicit attention part is monotone. No constant-free bracket recursion; brackets are Thm 1's intervals. | proved (structure), numerical (counterexample) |
| L10 | Exact strata: P_c = 0.020150641; clean single cross coincidences 97.172% of it (1024 patterns of probability 1.912e-5); tails beyond 1, 2, 3, 4 excess coincidences 2.83e-2, 4.02e-4, 3.77e-6, 2.6e-8 of P_c. With the a-priori bounds \|E a_out\| <= 0.3085, K b_out <= 71.85 the truncation must be after 3 (a) or 4 (b) excess coincidences. | proved (exact rationals) |
| L11 | Targets integrate exactly into subset-size weights ω_m (Prop. T): no target sampling is needed for a_out. | proved |
| L12 | Hybrids: the first block's kernel is certified by sampling alone; at first order the pathwise constant through the output RMSNorm is only log-divergent in eps (inflation 4.3 at position 0, <= 18 elsewhere), the "missing 1-D density estimate" is not needed; the constant itself (analogue of L6) is not evaluated. | structure proved; sizes numerical (forward_hybrid's) |

## 0. Setting (given: forward_dense Theorems R, L, Z; Props. O, N)

T = 64 token columns: step row S = positions 0..31, held-out row H = 32..63. An id pattern ι fixes
K_0 = [ι_a = ι_b]. Maps on symmetric PSD matrices with positive diagonal and on correlation matrices C:

    N(K)_ab = K_ab / sqrt(K_aa K_bb)                                   (stream RMSNorm; eps 1.19e-7 dropped, §7)
    Att(C)  = E[ (1/4) sum_{h=1..4} A_h C A_h^T ],   A_h = blockdiag(A_h^S, A_h^H) the causal softmax weights of
              head h of one KV group whose q_h (4 x 64 channels) and k (64 channels) have i.i.d. rows N(0, C)
    G(C)_ab = g(C_ab),  g(c) = c κ(c) = sum_k a_k² c^(k+1),  a_k² >= 0,  sum_k a_k² = E silu² = 0.355775519817

    K_(2l+1) = K_2l + Att(N(K_2l)),   K_(2l+2) = K_(2l+1) + G(N(K_(2l+1))),  l = 0..3,   K~ = N(K_8).

X_∞(ι) = E_targets Ψ_X(K~(ι), targets) for X in {a_out, b_out, a_norm, b0_norm} with Ψ of Props. O, N at c_n = 1
(product form of b). E[X]_∞ = sum_ι P(ι) X_∞(ι). This is the engine's `KAPPA_AT_INIT` limit for these two roles.

## 1. The certificate theorem

**Lemma A0 (invariants; proved).** For every id pattern and every k:
(a) K_k >= 0 entrywise. (b) The S x S block of K_k depends on ι only through the step row's own repeat pattern, and
likewise H x H: for rows without repeats K_SS = K_HH = R_k, one universal sequence. (c) For a clean single cross
coincidence (held position p = step position q, all else distinct) (K_k)_HS[u, v] = 0 unless u >= p and v >= q.
(d) For C >= 0 the summand Y = (1/4) sum_h A_h C A_h^T satisfies 0 <= Y_uv <= W_uv(C) := max{C_ab : a <= u, b <= v
in the rows of u, v}. (e) |E[A δ A^T]_uv| <= max{|δ_ab| : a <= u, b <= v}.
*Proof.* A_h is row-stochastic, nonnegative and causal within a row, so (A M A^T)_uv is a convex combination of
{M_ab : a <= u, b <= v}: (d), (e), and (a), (c) by induction with g(c) >= 0 on c >= 0 and g(0) = 0. (b): the law of
A^S is a function of the S columns of (q, k), whose law depends on C_SS only; G and N act entrywise given the
diagonal. ∎ (Theorem Z of forward_dense is (c) with an empty support.)

**Computed recursion.** K^_0 = K_0, E_0 = 0 (entrywise radii). For l = 0..3, with fresh independent samples:

1. C^ = N(K^), e = [N](K^, E): the interval evaluation of N, e_ab >= sup{|N(K')_ab - C^_ab| : |K' - K^| <= E},
   e_aa = 0. It needs K^_aa - E_aa > 0 (H1).
2. Y_1..Y_N i.i.d. group summands at C^; Att^ their mean, V^ their entrywise sample variance,
   r_uv = sqrt(2 V^_uv ln(2/δ') / N) + 7 W_uv(C^) ln(2/δ') / (3 (N - 1))  (Maurer–Pontil, range from A0(d)).
3. z >= sup over the tube of the increment: z_uv >= |Att(C')_uv - Att(C^)_uv| for every correlation matrix C' with
   |C' - C^| <= e entrywise (any of Lemmas A2, A3).
4. K^ <- K^ + Att^, E <- E + z + r.
5. C^ = N(K^), e = [N](K^, E); E <- E + γ(min(1, |C^| + e)) ∘ e + t_M, γ(x) = sum_k (k+1) a_k² x^k;  K^ <- K^ + G_M(C^),
   G_M the series cut at M terms, t_M = (E silu² - sum_{k<M} a_k²) the tail (diagonal: G(1) = E silu² exactly).

Final: K~^ = N(K^_8), e~ = [N](K^_8, E_8), and [Ψ_X] the interval evaluation of Ψ_X over the box (Prop. F below).

**Theorem 1 (proved).** Fix ι. On an event of probability at least 1 - 4 · 2080 δ' (the Bernstein intervals of the
2080 distinct entries of the four attention layers), if (H1) holds at each step and z satisfies 3, then
|K^_k - K_k^∞| <= E_k entrywise for all k, and X_∞(ι) lies in the interval [Ψ_X](K~^, e~) (after target integration,
Prop. T). Consequently, with 𝒫 the evaluated patterns, 𝒮_j sampled strata and the rest truncated,

    | E[X]_∞ - sum_{ι in 𝒫} P(ι) X^(ι) - sum_j P(𝒮_j) X^_j |
        <= sum_{ι in 𝒫} P(ι) rad(ι) + sum_j P(𝒮_j) (rad_j + ε_j^strat) + P(tail) B_X + ε_Adam,

rad the half-width of [Ψ_X], ε_j^strat the Bernstein radius of the pattern sample of stratum j (estimand bounded by
B_X), B_X the a-priori bound of §3, ε_Adam the eps -> 0 error of forward_dense F7 (2e-9 / 2e-6 relative).
*Proof.* Induction on the sublayers. Attention: K_+ - K^_+ = (K - K^) + [Att(C) - Att(C^)] + [Att(C^) - Att^];
C = N(K) is in the box of step 1 by the induction hypothesis, the second bracket is at most z by 3 (C and C^ are
correlation matrices, so is every point of the segment), the third at most r by the empirical Bernstein inequality
applied conditionally on C^ (fresh samples; range A0(d), which needs C^ >= 0: a sample mean of nonnegative
summands, so it holds for the computed recursion as well). SwiGLU: |g(c') - g(c)| <= γ(max(|c|, |c'|)) |c' - c|
because g' has the majorant γ with nonnegative coefficients; the truncation adds t_M |c|^(M+1) <= t_M. The pattern
sum is the law of total expectation with |X_∞(ι)| <= B_X on the truncated patterns. ∎

Remarks. (i) The norm is entrywise (a vector of 2080 radii), not one max norm: the functionals weight the 1024
cross entries by about 1/1024 each, and a single max norm loses the ratio max / mean of the cross radii (6 in the
run of §6, i.e. 6 to 36 in samples).
(ii) No width, no extrapolation, no M_X, no moment premise: every sampled quantity is bounded. (iii) The radii
obey a linear recursion: |X^ - X_∞| <= sum_k (Lip of the continuation after k) · (r_k + t_k) is its unrolled form;
the constants are §2's. (iv) Layer 0 needs no Lipschitz constant (K_0 is exact).

**Proposition F (final functionals; proved).** Given K~, a_out is linear in K~_HS:
ρ_a(l) = (K~_HS l)_a / sqrt(l^T K~_SS l), X_ac = sqrt(2/π)(ρ_a(1_S) - ρ_a(s_c)). On the box
|K~' - K~^| <= e~: numerator radius |l|^T e~_{aS}, variance radius |l|^T e~_SS |l| (it must leave the variance
positive: (H3)), and ρ's interval is the quotient of the two. Sizes: d a / d K~_ai sums to about 0.33-0.9 in l1
over the 1024 cross entries; the dependence on K~_SS is relative, |δa| / a <= |l|_1² |e~_SS|_max / (2 l^T K~_SS l)
<= 2.5 |e~_SS|_max (l = 1_S: 1024 / (2 · 208)). b_out is a quadratic form of the same X_ac (interval product);
a_norm is K~_aS K~_SS^-1 times a 32-dimensional Gaussian expectation of ζ_S m_c / den (forward_dense Prop. N):
it needs λ_min(K~_SS) (0.513, universal) and a sub-Gaussian, not bounded, inner sample. Only a_out is run here.

## 2. The Lipschitz constants

**(a) Normaliser (proved).** N is increasing in K_ab and decreasing in K_aa, K_bb (for K_ab >= 0): mixed-monotone,
so its interval evaluation is exact at the corners; first order |δC_ab| <= |δK_ab| / sqrt(d_a d_b) +
C_ab (|δd_a| / 2d_a + |δd_b| / 2d_b). The diagonals only grow: K_aa >= 1 + l · 0.3558 after l MLPs (A0(a), G(1)).
Run (pattern (15, 0)): d_min / d_mean = 1 / 1 (attention 0), 1.427 / 1.557, 1.887 / 2.167, 2.389 / 2.828 (attention
1..3), 3.54 mean at the end; the measured contraction max e / max E is 0.49, 0.33, 0.26.

**(b) SwiGLU kernel (proved; closed form evaluated by Gauss–Hermite, `constants.log`).** |g'(c)| <= γ(|c|):
γ(0) = a_0² = 0.04269, γ(0.1) = 0.0945, γ(0.2) = 0.150, γ(0.5) = 0.339, γ(1) = E silu² + E silu'² = 0.735258.
The unit diagonal carries no error. g' changes sign at c* = -0.08826: g is increasing on [c*, 1], in particular
on the cone of A0(a).

**(c) Attention kernel.**

**Lemma A1 (Price form; proved; checked in `runs/check_price.log`).** Let C_0, C_1 be correlation matrices,
δ = C_1 - C_0, C_s the segment. Write k~_s = R_s k^_s, q~_t = R_t q^_t (QK-normed and rotated, norm 8),
P_x the projection orthogonal to x. Then Att(C_1) - Att(C_0) = ∫_0^1 J(C_s)[δ] ds with

    J(C)[δ]_uv = E_C (1/4) sum_h { (A δ A^T)_uv                                                    [explicit]
        + δ_uv sum_{s,s'} C_ss' <D_us, D_vs'>                                (u != v)              [q rows]
        + sum_{a != b} δ_ab A_ua A_vb m_uavb <g_ua, g_vb>                                           [k rows, cross]
        + (1/2) sum_{a != b} δ_ab A_ua A_ub (2 (A C A^T)_uv - (C A^T)_av - (C A^T)_bv) <g_ua, g_ub>  [k rows, same, u]
        + the same with u and v exchanged },
    D_us = A_us P_{q_u} R_u^T (k~_s - sum_j A_uj k~_j) / |q_u|,      g_ua = P_{k_a} R_a^T q~_u / |k_a|   (64-vectors),
    m_uavb = C_ab - (C A^T)_av - (A C)_ub + (A C A^T)_uv,

all sums over positions of the row concerned, A = A_h, and A_ua = 0 for a > u.
*Proof.* Att(C) = E F(X; C), X the 320 rows N(0, C), F(X; M) = (1/4) sum_h A_h(X) M A_h(X)^T. d/ds = E F(X; δ) +
sum_{a<b} δ_ab sum_rows E ∂_{r,a} ∂_{r,b} F (Price / Gaussian interpolation; the diagonal is fixed). With the
model's eps > 0 in the QK norm F is smooth with bounded derivatives, so the identity holds also for singular C;
the formulas are those of eps = 0, whose norms dominate (|d x^/dx| <= 8 / |x|). ∇_{q_u} of the score (u, s) is
P_{q_u} R_u^T k~_s / |q_u|, ∇_{k_a} of the score (u, a) is g_ua; the softmax derivatives give the rest; the head
h's term depends on q only through q_u (row u of A) so the q rows contribute to the output (u, v) only from the
input entry (u, v); two different keys have no mixed score derivative. ∎
Check: at a generic C with a coincidence-like entry and a random symmetric δ, the signed form (100% of the code
path of `ld.lipschitz_bound`) against a central finite difference with common random numbers: rms difference
0.0088 (SS), 0.0050 (HS) against rms values 0.100, 0.076 and a law part of rms 0.027, 0.0027; per-entry Monte
Carlo se up to 0.013. (**numerical**)

Structure read off A1 (**proved**): a cross-block input entry moves only cross-block outputs (explicit, q, k-cross);
a within-block entry moves its own block (all terms) and the cross block (k-same only). The max -> max norm of the
explicit part is exactly <= 1.

**Lemma A2 (global constants; proved).** For all correlation matrices on the segment and all δ:

    cross block (u in H, v in S), C_HS >= 0, M_max = max C_HS:
        |J[δ]_uv| <= (1 + (64/62 + 2 c_32) M_max) |δ_HS|_max + 2 c_32 M_max |δ_within|_max  (4 c_32 without C >= 0)
    within a row block:   |J[δ]_uv| <= (1 + 64/62 + 8 c_32) |δ|_max = 15.55 |δ|_max   (C >= 0: 1 + 64/62 + 4 c_32 = 8.79)

with c_32 = min_p (32 E (64 / χ²_64)^p)^(1/p) = 1.6896 (p = 12.5) >= E max_{a <= 32} 64 / |k_a|².
*Proof.* q rows: sum_s |D_us| <= sqrt(sum_s A_us |k~_s - k-bar|²) / |q_u| <= 8 / |q_u|, so the term is at most
|C|_max |δ_uv| 64 / (|q_u| |q_v|) and E 64 / (|q_u| |q_v|) <= 64 E |q|^-2 = 64/62 (|q_t|² is χ²_64 exactly: unit
diagonal). k cross: |m| <= 4 |C|_max (<= 2 M_max when the block is nonnegative), |g_ua| <= 8 / |k_a| =: X_a, and
sum_{a,b} A_ua A_vb X_a X_b <= max X² . k same: |2 (ACA^T) - (CA^T)_a - (CA^T)_b| <= 4 |C|_max (2 M_max), and
sum_{a<b} A_ua A_ub X_a X_b <= (sum_a A_ua X_a)² / 2 <= max X² / 2; two sides. E max over 32 keys by the p-th
moment. ∎ These constants hold everywhere: no tube condition, no sampling. The loss is in |<g_ua, g_vb>| <=
X_a X_b (two directions in R^64: typically 1/8 of it) and in dropping the signs inside the expectation.

**(c1) Coupling bounds (proved; `constants.log`).** For bounded F of the R Gaussian rows,
|E_{C'} F - E_C F| <= sqrt(χ²(C' || C)) sd_C(F), χ² = prod_i (1 - a_i²)^(-R/2) - 1 <= exp((R/2) |A|_F² / (1 - |A|²)) - 1,
A = C^-1/2 (C' - C) C^-1/2, |A|_F <= |C' - C|_F / λ_min(C); TV <= sqrt(R/8) |A|_F. Dense KV group: R = 320,
sqrt(χ²) ~ 12.65 |δ|_F / λ_min; in max -> max form (|δ|_F <= 64 |δ|_max) 810 sd(F) / λ_min, about 280 at
sd(F) = 0.1, λ_min = 0.29, against 15.55 (A2) and 1.1 (A3). Dimension-dependent and unusable as the first-order
constant; used below at second order.

**Lemma A3 (sampled a-posteriori bound; proved).** For radii e (zero diagonal) and ρ = |e|_max let Z_uv(e; X, C) be
the expression of A1 with δ replaced by e, every bracket replaced by its absolute value per head, and the three
C-dependent factors widened: |m| + 4ρ, |2(ACA^T) - ..| + 4ρ, |sum C <D, D>| + ρ (sum_s |D_us|)(sum_s' |D_vs'|). Then
(a) for C' in the box of e around C^: |Att(C') - Att(C^)|_uv <= sup_{s} E_{C_s} Z_uv(e; X, C^);
(b) for every C_s in the box, E_{C_s} Z <= E_{C^} Z + θ sqrt(E_{C^} Z²), θ² = exp(160 α² / (1 - α²)) - 1,
    α = |e|_F / λ_min(C^) < 1 (H2);
(c) E_{C^} Z_uv is a mean over KV groups of a nonnegative variable with all moments below order 32; on the event
    {all |q_t|², |k_t|² >= 16} (complement: probability <= 320 · 1.33e-10 per group) it is at most about 37 ρ (1 + ρ).
*Proof.* (a) is A1 with the triangle inequality inside the expectation; the widening covers the explicit
dependence of the integrand on C_s. (b) is the chi-square bound of (c1) with R = 320. (c): A2's pathwise bounds
with X <= 2. ∎
So z = (Z-bar + concentration radius)(1 + θ ·) is a valid step 3 of Theorem 1. It is self-validating in the
interval-Newton sense: (H1)–(H3) are checked on the computed radii. Nothing in it is fitted; the samples enter
only through bounded-variable concentration.

**Numbers at the dense trajectory** (pattern (15, 0); N = 4e5 groups per attention layer, N_J = 100 groups for Z;
`runs/p15q0.log`; **numerical**):

| sublayer | λ_min(C^) | MC radius r: SS mean / max, HS mean / max | input radii e (SS max, HS max) | Z: law part / explicit part (SS, HS) | A2 constant used | θ of A3(b) |
|---|---|---|---|---|---|---|
| attention 0 | 0 (exact input) | 2.40e-4 / 1.33e-3, 7.5e-5 / 4.1e-4 | 0 | none needed | none | — |
| attention 1 | 0.279 | 2.43e-4 / 9.5e-4, 5.0e-5 / 2.7e-4 | 7.3e-4, 4.1e-4 | 7.7%, 6.8% | 15.55; 1 + 4.41 · 0.66 | 0.41 |
| attention 2 | 0.356 | 2.44e-4 / 7.8e-4, 3.9e-5 / 2.1e-4 | 1.04e-3, 5.3e-4 | 7.9%, 10.6% | same | 0.79 |
| attention 3 | 0.382 | 2.43e-4 / 6.9e-4, 3.2e-5 / 1.6e-4 | 1.30e-3, 5.7e-4 | 7.9%, 15.1% | same | 1.47 |

Entry sd of a group summand: 0.015 (within), 1.0e-3 to 2.3e-3 (cross block). The sampled law part is 7-15% of the
explicit part, whose max -> max norm is <= 1: an effective attention constant 1.08-1.15 against A2's 15.55.

Radii along the 8 sublayers (max / mean over the block, after each MLP):

| after block | A3 (sampled): SS | A3: HS | A2 (closed form): SS | A2: HS |
|---|---|---|---|---|
| 0 | 1.48e-3 / 2.5e-4 | 6.0e-4 / 7.9e-5 | same | same |
| 1 | 3.15e-3 / 8.2e-4 | 1.12e-3 / 1.6e-4 | 1.55e-2 / 1.26e-2 | 7.7e-3 / 5.1e-3 |
| 2 | 4.89e-3 / 1.75e-3 | 1.56e-3 / 2.4e-4 | 0.138 / 0.130 | 0.059 / 0.047 |
| 3 | 6.71e-3 / 3.05e-3 | 1.95e-3 / 3.3e-4 | 1.70 / 1.50 | 0.44 / 0.35 |

With the sampled constants the radii grow additively (about r + 1.1 e per layer, the normaliser contracting by
1/d): the continuation's Lipschitz constant is about 1 in the units of K~. With A2 they grow tenfold per layer
(x 1150 over three layers).

**(d) Final functionals.** Prop. F: closed forms, interval-evaluated. No constant larger than 2.5.

**(e) Hybrids: first order through the output RMSNorm** (sizes from `forward_hybrid`, `decay_bias` = -4 law).
- Total variation (proved, eps-free): |Γ(Σ') - Γ(Σ)|_max <= 2 TV <= 2 · 5.679 |Σ' - Σ|_F / λ_min: 16.1 / λ_min per
  unit of one Gram entry, 727 / λ_min in max -> max form; with the chi-square form and the numerical sd 0.07 of an
  entry of Ψ: 1.1 / λ_min per entry, 51 / λ_min max -> max. Against true entry derivatives 0.05-0.2. Through two
  further delta blocks this needs N >= 1e13 heads: not usable as the first-order constant; usable as A3(b)'s tube
  coverage (R = 258: θ² = exp(129 α² / (1 - α²)) - 1).
- Pathwise (Price with the unit diagonal: one derivative per input position, a != b). The output position t >=
  max(a, b) can receive both derivatives, so the factor is E[(ms_t + eps)^-1] E ms_t = Λ_{t,2} for t >= 1 and
  Λ_{0,1} at t = 0 (position 0 has one input position): 4.3 (t = 0), 18, 9.2, 6.0, 4.4 (t = 1..4), 2.4-2.8 late
  (**numerical**, forward_hybrid §3.3). By its Prop. 3.3(c) these are bounded uniformly in eps for t >= 2 and
  diverge only like ln(1/eps) at t = 0 (order 1/2) and t = 1 (order 1) (**heuristic** for t >= 1: the engine's
  `DELTA_RULE_ROWS`). So at first order nothing explodes and the 1-D density estimate, needed at j >= 3, is not
  needed. What is missing is the number: the analogue of A3's Z for the delta rule (mixed second derivatives of
  the scan, per head, by automatic differentiation) was not built. A closed-form analogue of A2 would carry these
  Λ and the scan's degree (t + 1 factors) and be far looser than dense's 15.55.

## 3. Exact stratification and targets

**Proposition S (proved; exact rationals, `runs/strata.log`).** Ids i.i.d. uniform over K = 50304 on 2 x 32
positions; excess j = 64 - number of distinct ids. X_∞(ι) = 0 unless the rows share an id (Theorem Z; within-row
repeats alone do not matter).

| excess j | P(j) | P(j and a cross-row coincidence) | share of P_c | tail share beyond j |
|---|---|---|---|---|
| 0 | 0.9606999 | 0 | 0 | 1 |
| 1 | 3.854961e-2 | 1.958075e-2 | 0.9717187 | 2.828e-2 |
| 2 | 7.413190e-4 | 5.617941e-4 | 2.787971e-2 | 4.016e-4 |
| 3 | 9.101423e-6 | 8.016502e-6 | 3.978e-4 | 3.772e-6 |
| 4 | 8.0186e-8 | 7.5480e-8 | 3.746e-6 | 2.618e-8 |

P_c = 0.020150641. The j = 1 stratum is exactly the 1024 clean single coincidences (p, q), each of probability
1.912183e-5; by A0(b) they share the universal within-row sequence R_k and differ only in the cross block.
j = 2: a cross coincidence plus one within-row repeat, a double cross coincidence, or an id shared by three
positions: about 1e6 pattern classes, to be sampled from their exact conditional law.

Truncation (proved bounds, numerical centres). |E_targets a_out(ι)| <= sqrt(2/π) · 2 · E sum_{c in C} |π_c - 1/K| <=
0.3085 for every ι (E sum_{c in C} π_c = 0.192758, E D = 28.2139), and K b_out <= (2/π) · 4 · E D = 71.85. Against
the conditional centres 9.8e-4 and 8.85e-3 (forward_dense) the ratios are 315 and 8.1e3, so the truncated mass
costs, relative to the centre: beyond j = 1: 8.9 (a), 230 (b): **the single-coincidence classes alone do not
certify anything**; beyond j = 2: 12.6% (a), 3.3 (b); beyond j = 3: 0.12% (a), 3.1% (b); beyond j = 4: 2e-4 (b).
So a_out needs strata j <= 3, b_out j <= 4 (or a sharper a-priori bound: |X_ac| <= 2 sqrt(2/π) times the canonical
correlation of the held coordinate with the step row, which is small but known only after the recursion).
Stratum sampling with the a-priori range costs n >= 3 B ln(2/δ) / (allowed error): for a at j = 3 about 1.4e3
patterns, for b at j = 3 about 2e4.

**Proposition T (targets; proved).** For a_out, a = sum_{c in C} (π_c - 1/K) f(I_c), I_c the set of step positions
whose target is c and f(I) = sqrt(2/π) mean_a [ρ_a(1_S) - ρ_a((1/K - 1_I)/32)], which depends on the targets only
through I. Hence

    E_targets a = sum_{m=1}^{32} ω_m sum_{|I| = m} f(I),      ω_m = sum_c (π_c - 1/K) π_c^m (1 - π_c)^(32 - m),

with ω_m C(32, m) = 0.08864, 0.04554, 0.02830, 0.01644, 0.00818, 0.00342, 0.00120, 3.6e-4, 9.2e-5, 2.0e-5 for
m = 1..10 (sum 0.192197). m = 1, 2 are 528 exact terms; larger m by uniform subsets with the bounded f, or by
enumeration to m = 4 (41 448 terms) and the bound 2 sqrt(2/π) on f beyond. The run below samples targets instead
(2e4 draws, Bernstein). For b_out and the norm role the targets enter through D and the class partition in the
same way (functions of the partition of the 32 positions; the partition's law is explicit).

## 4. What is certified, and what is not

**(a) Kappa intervals.** With certified intervals [m_X^-, m_X^+] (m_X^- > 0) for the four means of a pair (g, h),
each at confidence 1 - α_X, simultaneously with probability >= 1 - sum α_X:

    κ_g in [B_g^- / A_g^+, B_g^+ / A_g^-],      B_g A_h / (A_g B_h) in [B_g^- A_h^- / (A_g^+ B_h^+), B_g^+ A_h^+ / (A_g^- B_h^-)].

Relative half-widths ε per mean give a ratio within ((1 + ε)/(1 - ε))²: quarter octave at ε = 4.33%. For dense
`out.weight` P_c cancels (κ = E[b | c] / E[a | c]); for `norm.weight` B is certified outright (forward_dense F3)
and only A remains. A suggested split of the 4.33%: 0.1% pattern tail, 0.3% targets and Adam's eps, 3.9% recursion.
What is certified is X_∞, the limit the engine's kappa is defined as; nothing about the finite proxy (the
limit-to-execution gap is `KAPPA_AT_INIT`'s, unchanged).

**(b) Hybrids at B = 1.** The centres are O(1) (common mode: cross kernel 0.041 against a diagonal 0.29), so the
all-distinct pattern (probability 0.9607, one recursion) carries the mean, the j = 1 stratum (2016 patterns, 3.85%)
must be evaluated or sampled, and j >= 2 (7.5e-4) is truncated with the a-priori bound. A limit-direct recursion is
feasible: per delta block a mean of the bounded Ψ_h (entries in (-1, 1), forward_hybrid Thm 2) over heads sampled
at the current Gram (16 512 Gaussians and 768 taps per head, two 32-position scans); entry sd 0.06-0.07, so an
absolute accuracy 1e-3 (2.5% of 0.041) needs about 1e5-1e6 heads per block. The first delta block is certified by
sampling alone (its input Gram is exact). Blocks 2, 3 and the final attention need the first-order constant of
§2(e): it closes in principle (finite, log in eps), the TV form does not close numerically, and the sampled form
was not built. **Not certified here.** The limit's `decay_bias` law must be fixed first (F3).

**(c) `tok.weight`.** Not forward-only: a limit-direct evaluation needs the backward kernels of the same chain
(gradient Grams through the attention and SwiGLU blocks) and the stepped forward, in which Adam's sign of the
embedding gradient re-enters every trunk matrix, i.e. the forward–backward `tp.law` / `tp.kernel` recursion of
`cl-kappa-exact-a2` with Stein (Z-dot) terms. Its limit is also exactly 0 off the coincidence event.

**(d) Engine consequences.**
- The unmerged kernel branch refuses Adam here (`origin/cl-kappa-exact-a2:tensor_engine/tp/limits.py:299-307`,
  "E[X psi(Y)] is over a non-Gaussian law"). By Theorem R(b) the refusal is not needed. The rule that should
  replace it: *a gradient factor whose particle axis is the residual stream's (every summand of the stream is the
  output of a Gaussian matrix applied once, or a Gaussian embedding row; entrywise nonlinearities act only on other
  axes) is Gaussian across its token columns with covariance the recursion's Gram, and stays so through a
  normaliser over that axis (which divides by a deterministic limit): classify it `gaussian` with covariance K~.*
  Then `out.weight` is the one-Gaussian case (`sign_gain`: Prop. O) and `norm.weight` the two-Gaussian case
  (readout row times stream particle: Prop. N). Non-Gaussian are the head-channel and MLP-hidden axes only.
- A0(b), A0(c): the within-row sequence is universal and the cross block is supported on [p, 31] x [q, 31]; an
  implementation evaluates R_k once at high accuracy and 1024 small cross blocks.
- The pattern expectation must be stratified exactly (Prop. S); sampling ids as the particle program does leaves
  98% of the replicas at an exact zero.

## 5. Does the first-order route close, and the alternatives

**The closed-form route (A2) does not close.** At N = 4e5 the A2 radius of a_out on pattern (15, 0) is 0.61
against a centre 2.25e-3 (274 times the centre), 1.06e4 times the sampled-constant radius. Radii scale at best like
N^-1/2, so 1% needs N = 3.0e14 groups per attention layer and pattern (4.33%: 1.6e13). The dominating map is the
attention kernel's **law part within a row block** (k rows: 13.5 of the 15.55; with the cone refinement 6.8 of
8.79, which lowers the product by 5.5 and changes nothing). The normaliser (contraction 0.26-0.49), SwiGLU (slopes
0.04-0.34 on the entries met) and the final functional are harmless.

**The sampled route (A3) closes numerically, and is sound, but is not yet theorem-grade** (§6).

**Alternatives.**
(i) Nested antithetic MLMC (abstract C4): unbiased under Lipschitz continuity alone, and here every summand is
bounded so its moment requirements are free; but the composition has four sampled layers, for which C4's level
laws degenerate (r -> 1). Not pursued: A3 makes it unnecessary. (**heuristic**)
(ii) The conditional ratio κ_out = E[b | c] / E[a | c]: P_c cancels exactly, but b is quadratic and a linear in
K~_HS, so a common scale error of the cross block does not cancel. No gain in constants. (**proved** structure)
(iii) Monotone brackets. True: positivity (A0(a)); g increasing on [c*, 1]; the normaliser mixed-monotone; the
explicit attention part entrywise increasing and nonexpansive. False: monotonicity of Att. Where the explicit
Jacobian vanishes identically (output (u, v), input (a, b) with u < a, b <= v) the dependence is the same-factor
law term alone, of no fixed sign: d Att_(2,30) / d C_(3,7) = -2.41e-5 ± 0.25e-5 at the Gram after block 0 of
pattern (15, 0) (34 entries below -4 se; `runs/mono_check.log`, **numerical**). A two-sided bracket must therefore
bound the law part, which is A2 or A3: the bracket recursion is Theorem 1's interval recursion and nothing
cheaper. I found no order (entrywise or Loewner) in which Att is monotone. (**proved** except the counterexample)

## 6. The run: one conditional mean

`run_pattern.py`, pattern (15, 0) (held position 15 repeats step position 0), all 64 x 64 entries tracked,
N = 4e5 KV groups per attention layer, N_J = 100 groups for Z, δ' = 1e-3 / 2e4, 2e4 target draws. About 5 min per
layer on one contended thread (0.6-0.85 ms per group; Z: 0.7 s per group).

    E[a_out | pattern (15, 0)] (targets integrated) = 2.2487e-3
        propagated radius (A3 constants, no law coverage)          5.77e-5   (2.6%)
        target integration (empirical Bernstein, 2e4 draws)        4.95e-5   (2.2%)     -> [2.141e-3, 2.356e-3]
        same with A2's closed-form constants                       0.612     (27 000%)

Independent rerun (other seeds) with the law coverage of A3(b) applied at every layer (`runs/p15q0c.log`):

    E[a_out | pattern (15, 0)] = 2.2523e-3
        propagated radius (A3 with coverage; θ = 0.41, 0.94, 3.43)  1.107e-4  (4.9%)
        target integration                                          4.96e-5   (2.2%)     -> [2.091e-3, 2.413e-3]  (7.1%)

The two centres differ by 3.6e-6 (0.16%), 16 and 31 times less than the two propagated radii (one pair of runs;
the radii accumulate 2080 entrywise worst cases per layer). With exact targets (Prop. T) the covered interval is
4.9%, the uncovered 2.6%, against the 4.33% budget.

forward_dense's uncertified value for this pattern: 2.32e-3 (800 heads, 64 target draws).

**Why this interval is not yet a theorem** (each is a finite, listed piece of work, none a missing idea):
1. *Concentration of Z.* The run uses mean + 3 se over 100 groups (relative se <= 5.4%). A3(c)'s range 37 ρ makes
   the Bernstein range term <= 5% of ρ only at N_J >= 3e4 groups (about 6 core-hours per layer as written; the
   code computes all 1024² pairs where 528² are nonzero).
2. *Law coverage of the tube* (A3(b)): applied in the rerun only; θ = 0.41, 0.94, 3.43 there (|e|_F = 8.7e-3,
   2.2e-2, 4.8e-2), i.e. the sampled bound is multiplied by 1.4 to 4.4 and the factor feeds itself; θ <= 0.1 needs |e|_F <= 3e-3, about N = 4e7 for the within-row blocks
   (computed once: A0(b)). A second-order Price bound would replace the exponential by a linear term; not derived.
3. *Arithmetic.* Floating point without outward rounding; Gauss–Hermite values of a_k² and E silu² without an
   interval enclosure (the dropped Mehler tail is -5.6e-17 in floating point); float32 Gaussian draws for the kernel
   samples; the stream norm's eps 1.19e-7 and the QK norm's eps dropped (relative 1e-7).
Also: only a_out is evaluated; one pattern of 1024; strata j = 2, 3 untouched.

**Sample counts and cost for 1% of a conditional centre** (**heuristic** extrapolation of the run). The cross-block
radii are in the Bernstein range regime (7 W ln(2/δ') / 3N = 1.0e-4 W at N = 4e5, against sd terms 1e-5), so they
fall like 1/N until N ~ 4e6. Target: propagated radius 2e-5 (0.9%) with targets exact (Prop. T): N ~ 2e6-4e6
groups per layer and pattern, e_k (cross block, mean) ~ 1e-5 per layer, within-row radii ~ 1e-4 (their effect is
relative: 2.5 |e~_SS|). The 4.33% budget is met for this pattern already at N = 4e5 once targets are exact (2.6%).
All 1024 patterns: 1024 x 4 x 2e6 = 8e9 group blocks of 20 480 Gaussians, about 1.5e3 core-hours as written,
one to two orders less with the universal within-row block computed once, the cross block sampled conditionally
and a GPU. For comparison (forward_dense F6, map #437): the three-width particle estimator needs about 5e7
(a_out) and 2e6 (b_out) replicas, each a tape run of minutes (GDN at V/2 on master: 56 min), and still carries no
certificate. The limit-direct evaluation is 4-6 orders cheaper and its error is bounded.

## 7. Hypotheses, and what failed or is open

Hypotheses of Theorem 1 as used: forward_dense's Theorems R, L (the limit is this recursion; exact arithmetic;
Gaussian init of F3's limit law); fresh independent samples per layer; (H1) positive lower diagonals; for A3,
(H2) |e|_F < λ_min(C^) and the unproved-here concentration item 1; (H3) positive lower variances in Prop. F; the
eps of the two norms dropped (the QK norm's eps only shrinks the derivatives used; the stream norm's changes K~_aa
by 4e-8).

Failed or open:
- No theorem-grade number: the closed-form constants fail by 1e4 in radius (1e8-1e9 in samples); the sampled
  constants close numerically but with the three gaps of §6.
- The tube coverage by the chi-square bound is exponential in N^-1 |e|_F²; it forces the universal block to
  N >= 4e7. A second-order pathwise bound is the fix; not derived.
- b_out, a_norm, the pattern average, strata j >= 2 and the exact target sum are specified, not run.
- Hybrids: no first-order number; only the structure and the TV constants.
- No monotone order for the attention kernel; no constant-free bracket.
- A2's cross-block same-factor constant in `run_pattern.py` is the sign-free 4 c_32 M_max (the cone value is
  2 c_32 M_max); the conclusion does not depend on it.
