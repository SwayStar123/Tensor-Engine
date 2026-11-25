# scout_structure: what makes a certified, affordable κ after gap 2

Pattern (15, 0), dense Llama limit, a_out (Prop F corrected), N = kernel groups per attention layer.
Scripts (repo root, fixed seeds, `torch.set_num_threads(1)`), each with its log:
`traj_grad.py` (trajectory at N = 2e4, pathwise gradients g_l = ∂a_out/∂(attention-l output), scalar variances,
antithetic test; saves `traj.pt`), `budget.py` (the reference run's interval recursion re-run per source),
`remainder.py` (second-order size of the mean-value form), `finite_rate.py` (finite-width bias at n = 256..2048).
`ld.py` is a verbatim copy of the reference run's code. Labels: PROVED, NUMERICAL, LOG-READING (reference run
`HARD_kappa_certificate.d/limit_direct/runs/p15q0{,c}.log`), ESTIMATE (arithmetic on numerical inputs), OPEN.

## 0. Ranking (argued in §4)

1. **Mean-value form with pooled scalar confidence intervals (MV, §2.1)**: first-order error = Σ_l ĝ_l·ξ_l,
   certified by one empirical-Bernstein interval per layer pooled over all patterns. Removes from the first order
   the 2080-entry union bound, the Z concentration (N_J ≥ 21240 groups at 0.76 s each), θ, and the wrapping; gap
   2's Z2 is reused for the second-order remainder. Gain ≥ 100x in groups for the stratum mean (ESTIMATE).
2. **GDN/KDA extension, built on MV**: release blocker; with MV it needs only bounded forward samples (Ψ ∈ (−1, 1))
   plus a crude second-order tube bound, not a sharp first-order Z functional with unbounded summands.
3. **Finite-width remainder**: Theorem L's forward half is PROVED here by an elementary exact structure (Lemma W1),
   no Tensor Programs needed; a rate is not needed for κ_∞ and is not measurable at feasible seed counts.

## 1. Where the cost goes (θ neutralised)

**Costs per group** (LOG-READING): kernel 226 s / 4e5 = 0.57 ms; Z 76 s / 100 = 0.76 s (it forms all
(u, a, v, b) pairs, 64-dim inner products). Gap 1(e)'s N_J = 21240 is 4.5 h per layer, 13 h per pattern, against
15 min per pattern for the four kernel layers at N = 4e5.

**Radius budget of a_out at N = 4e5** (NUMERICAL, `budget.log`; my re-run of the interval recursion gives
5.70e-5 without coverage, reference 5.77e-5; 1.08e-4 with coverage, reference 1.107e-4). Single-source runs add up
(5.683e-5 vs 5.699e-5). Share of the 5.68e-5:

| source | layer 0 | 1 | 2 | 3 | total |
|---|---|---|---|---|---|
| MC variance term, within blocks | 6.3% | 2.4% | 1.1% | 0.5% | 10.3% |
| MC variance term, cross block | 14.1% | 6.7% | 4.0% | 2.6% | 27.4% |
| MC range term 7WL/3N, within | 2.2% | 1.1% | 0.6% | 0.4% | 4.3% |
| MC range term, cross | 27.6% | 14.6% | 9.3% | 6.6% | 58.1% |

Range terms 62%, cross block 85%, layer 0 50%. The cross range dominates because W_uv = 1 downstream of the
coincidence (C_HS(15, 0) = 1 at layer 0) while the entry sd is 1e-3..2e-3; MP's sd and range terms cross at
N ≈ 49 W² L/(18 V) ≈ 1e7 (ESTIMATE). Scaling (variance N^-1/2, range N^-1; `budget.log`):
N = 1e5: 1.85e-4; 4e5: 5.68e-5; 1.6e6: 1.96e-5; 6.4e6: 7.6e-6; 2.6e7: 3.2e-6; 1e8: 1.5e-6.
**Coverage factor** (full runs): x1.89 at 4e5 (θ = 0.41, 0.93, 3.33), x1.08 at 6.4e6 (θ ≤ 0.22), x1.02 at 1e8.
**Z concentration** (gap 1(d) range term, uniform in the entry; sensitivity of the a_out radius to a uniform unit
radius at layers 0..3: 0.507, 0.311, 0.215, 0.160): adds 6.9e-3 at N_J = 100, 3.2e-5 at N_J = 21240
(56% of the kernel radius at 4e5), 6.8e-6 at 1e5 (NUMERICAL from the sensitivities, ESTIMATE in the uniform shape).
**Union bound**: L = ln(4e7) = 17.5 entrywise vs ln(16/1e-3) = 9.7 for one scalar per layer: x1.34 on variance
terms, x1.8 on range terms. **Wrapping**: interval propagation 5.70e-5 vs exact linear propagation of the same
entrywise radii Σ|g_l| r_l = 5.17e-5: only 10%. Targets: 4.95e-5 by sampling, removed by Prop T (exact).

**Attack first**: within the box method, the Z concentration (it costs 50x the kernel's wall time for half the
radius) and the cross-block range terms; both disappear from the first order under MV (§2.1).

## 2. Structural facts

### 2.1 Mean-value form, pooled (PROVED identity; OPEN remainder bounds; NUMERICAL gains)

Notation: Φ^A(K) = K + Att(N(K)), Φ^M(K) = K + G(N(K)), f the final functional; T_l = f∘Φ^M_3∘Φ^A_3∘..∘Φ^M_l
(attention-l output ↦ a_out), U_l = T_l∘Φ^A. Computed: K^_{2l+1} = K^_{2l} + Att^_l, K^_{2l+2} = Φ^M(K^_{2l+1}),
â = f(K^_8); true a* = U_0(K_0); C^_l = N(K^_{2l}), x_l = K^_{2l} + Att(C^_l), ξ_l = Att^_l − Att(C^_l).

**Proposition MV.** (i) â − a* = Σ_{l=0}^{3} [T_l(x_l + ξ_l) − T_l(x_l)] (MLP exact; its series enclosure adds as
in Theorem 1). (ii) For any ĝ_l independent of the layer-l samples given F_l (σ-field of layers < l), with
s_i = ĝ_l·Y_i: â − a* = Σ_l (mean_i s_i − E[s | F_l]) + Σ_l (∇T_l(x_l) − ĝ_l)·ξ_l + Σ_l R_l,
|R_l| ≤ ½ sup_{t∈[0,1]} |D²T_l(x_l + tξ_l)[ξ_l, ξ_l]|. (iii) For independent patterns ι with fresh samples,
conditionally on all patterns' F_l the s_{ι,i} are independent (not identically distributed) and bounded, so
Maurer–Pontil Thm 11 gives one interval per layer for Σ_ι P(ι) (mean s_ι − E s_ι), range max_ι Σ_uv |ĝ_ι,uv| W_ι,uv
(centre each pattern by an independent pilot mean so V_n carries no between-pattern spread).

*Proof.* (i) U_l(K^_{2l}) = T_l(x_l); T_{l−1}(K^_{2l−1}) = U_l(Φ^M(K^_{2l−1})) = U_l(K^_{2l}); so
T_l(x_l + ξ_l) − T_l(x_l) = U_{l+1}(K^_{2l+2}) − U_l(K^_{2l}) for l < 3 and = â − U_3(K^_6) for l = 3; the sum
telescopes to â − U_0(K_0). (ii) Taylor with integral remainder; ∇T_l(x_l) is F_l-measurable (x_l uses layers < l
only); E[ξ_l | F_l] = 0; s_i i.i.d. given F_l because ĝ_l is fixed and the layer-l groups are fresh. (iii) Fresh
samples per pattern and layer; MP Thm 11 is stated for independent, non-identical [0, 1] variables. ∎

Needed (OPEN, routine given gap 2): an enclosure of R_l (D²Att over the tube = gap 2's Z2 in two directions, θ on it
is harmless; D²N, D²G = g'' majorant, D²f closed forms) and of the gradient-error term
|(∇T_l(x_l) − ĝ_l)·ξ_l| ≤ Σ|∇T_l − ĝ_l| r_l (an adjoint interval recursion with Jᵀ sampled at modest N). Both are
products of two small quantities, evaluated on a box that may now be coarse.

**Numbers** (NUMERICAL, `traj_grad.log`, `budget.log`, `remainder.log`). Per-layer scalar sd(ĝ·Y) = 1.91e-4,
1.02e-4, 6.9e-5, 5.2e-5; ranges Σ|ĝ|W = 0.157, 0.083, 0.053, 0.037. One pattern: scalar MP radius 2.15e-5 at
4e5 (vs entrywise Σ|g|r 5.17e-5, interval 5.70e-5, with coverage 1.08e-4, plus Z concentration), 2.8e-6 at 4e6,
4.8e-7 at 4e7 (4.5x below Σ|g|r). It is range-dominated per pattern; pooled over the 1024 j = 1 patterns
(ESTIMATE: every pattern's sd and range taken equal to (15, 0)'s) the radius of the stratum mean is 1.3e-6 at
N = 1e4, 4.7e-7 at 4e4, 1.1e-7 at 4e5 per pattern, i.e. 0.05% of the stratum centre 9.8e-4 at N = 4e4, against
~2.6% per pattern for the box at 4e5 (which adds linearly over patterns). Realised second-order term (CRN
surrogate continuation, two noise draws per layer at N = 4e5 noise): |R_l| ≤ 6e-12, ratio to the first-order term
3e-6..3e-4, scaling x100 at 100x the noise (quadratic, as it must). A worst-case enclosure of R_l will be much
larger (OPEN; it loses the cancellation of ξᵀHξ).
Gradient structure: |g_l|_1 on the within blocks is 1.0-1.3% of the total (6.2e-3 of 0.49 at layer 0): a_out sees
the within-row noise almost only through the cross block.

### 2.2 The other candidates

(a) **|.| outside the expectation** (PROVED bound on the gain): the explicit part of j is pathwise ≥ 0
(A_ua A_vb + A_ub A_va ≥ 0, e ≥ 0), so Σ e_ab |E j_uv,ab| ≥ E Z1_uv − E Z1^law_uv; the gain is at most the law
share of E Z, 7.6% (SS, layer 3) to 17% (HS, layer 3) (LOG-READING of the parts). Cost: a 2080 x 2016 sampled
Jacobian, 4.2e6 intervals (L = 24 instead of 17.5). Not worth it; MV takes the signs exactly.

(b) **Row-block autonomy** (PROVED A0(b), refereed): for repeat-free rows K_SS = K_HH = R_k, so 1056 of the 2080
entries per layer are one universal block, computable once at large N. It removes 14.6% of the a_out radius at
4e5 (the within sources) and, more usefully, 98% of |e|_F² (layer 3: |e|_F = 4.8e-2, cross part ≈ 6e-3;
ESTIMATE from the log's means), hence most of θ: α_3 drops from 0.125 to ≈ 0.02 (θ ≈ 0.25) when the universal block
is run at 4e7 once. The cross block still needs whole groups per pattern (both rows' A), so per-pattern cost per
group drops only by the two within products (≈ x0.5, ESTIMATE).

(c) **Variance reduction with valid intervals.** Antithetic q → −q (scores negated, same law): pair-mean sd
9.7e-5, 4.6e-5, 2.8e-5, 1.9e-5 vs independent-pair 1.35e-4, 7.2e-5, 4.9e-5, 3.7e-5: variance x0.52, 0.40, 0.32,
0.27 (NUMERICAL); valid with pairs as MP units. It doubles the range term per group, so it pays only where the
variance term dominates: in the pooled MV interval (yes), in the per-pattern box at N < 1e7 (no). Radial
Rao–Blackwellisation: the kernel F depends on q, k only through directions (QK norm), nothing to integrate; Z's
radial factors are dependent across positions under C ≠ I. No control variate with an exactly known mean found
(Att(I) has none; the explicit term is the estimand's bulk, not a known mean).

(d) **Structured enclosures**: wrapping costs 10% (§1), so PSD/operator balls gain ≤ 10% at first order. θ's
|e|_F/λ_min could be replaced by sup_{|Δ| ≤ e} |C^-1/2 Δ C^-1/2|_F (exact in A3(b)'s proof); not evaluated (OPEN);
(b) and gap 2 make it moot.

(e) **Range-free concentration**: for Y ≥ 0 i.i.d., P(EY − Ȳ ≥ t) ≤ exp(−Nt²/(2EY²)) (PROVED: e^{−x} ≤ 1 − x + x²/2
on x ≥ 0, then Chernoff). With gap 1(b)'s √M2 = 11.229ρ this needs N_J ≈ 5e6 for 5% of E Z ≈ 0.6ρ (19x loose
moment bound); with an empirical E Y² the range re-enters as W L/N (coefficient 1 instead of 7/3). Catoni / MoM
need a certified variance bound, whose own interval carries W sqrt(L/N). No gain at feasible N. The functional
replacement asked for is MV: one interval per layer for a_out, not 2080 entrywise.

(f) **Deterministic integrals**: at layer 0 the within-row scores of a query are i.i.d. given q̂_u (K_0 = I there),
so softmax moments reduce to 1-D integrals by 1/D^k = Γ(k)^-1 ∫ t^{k−1} e^{−tD} dt (e.g. E Σ_s A_us² =
(u+1) ∫ t E[e^{2s} e^{−t e^s}] (E e^{−t e^s})^u dt) (PROVED identity). Only the universal layer-0 diagonal-type
entries; off-diagonal and later layers couple rows. Narrow.

## 3. The finite-width remainder

**Lemma W1 (exact conditional structure; PROVED).** Width n, head dim 64, H = n/64 query heads, G = n/256 KV heads,
hidden m = 11n/4, all weights independent with entries N(0, 1/fan_in), embedding rows N(0, I_n), norm gains 1,
norm eps = 0. Stream X_l ∈ R^{64 x n}, K_l = X_l X_lᵀ/n, F_l = σ(X_0, weights of sublayers < l). Then
E[K_{l+1} | F_l] = K_l + Att(N(K_l)) (attention sublayer), = K_l + G(N(K_l)) (MLP sublayer), and E[K_0] = K_0,
with Att, G, N exactly the limit maps. Writing S = O Oᵀ/n (head outputs O), S^g the group-g term,
Var(K_{l+1,ab} | F_l) = Var(S^g_ab | F_l)/G + E[S_ab² + S_aa S_bb + K_aa S_bb + K_bb S_aa + 2K_ab S_ab | F_l]/n.
*Proof.* RMSNorm gives Z = D^{-1/2}X, D = diag K, so ZZᵀ/n = N(K) =: C exactly. Columns of W_q, W_k, W_v are
independent N(0, I/n) and independent of F_l, so every query/key/value channel is, given F_l, an independent
N(0, C) vector over positions: each KV group's (q_1..q_4, k) has exactly the law defining Att, and its 64 value
channels V_g are independent of (q, k). O_h = A_h V_g; Y = O W_oᵀ with W_o independent of (F_l, O), so the channels
of Y are i.i.d. N(0, S) given (F_l, O): E[YYᵀ/n | F_l, O] = S, E[XYᵀ | F_l, O] = 0, and
Var((YYᵀ)_ab/n) = (S_ab² + S_aa S_bb)/n, Var((XYᵀ + YXᵀ)_ab/n) = (K_aa S_bb + K_bb S_aa + 2K_ab S_ab)/n, uncorrelated
(odd Gaussian moments). E[V_g V_gᵀ | A] = 64C gives E[S | F_l] = (64/n) Σ_h E[A_h C A_hᵀ] = Att(C) (64H = n), and
S = G^{-1} Σ_g S^g with S^g i.i.d. given F_l. MLP: hidden unit j is silu(Zw1_j) ⊙ Zw3_j with independent N(0, C)
vectors, so E[u_a u_b] = E[silu silu](C_ab) C_ab = g(C_ab) (Mehler, unit diagonal), and W_2 acts as W_o. ∎
So the width-n Gram is the limit recursion driven by martingale noise of conditional variance O(1/n): **the finite
network at init is a Monte Carlo of the limit recursion with G = n/256 groups per layer and its own input noise.**
Each weight matrix is used once in the forward pass, so no Gaussian conditioning on earlier uses (the TP machinery,
and "dependence of weights across layers") is needed for the forward half. The QK-norm singularity is identical at
every n (head dim fixed), so it is not a width issue: it enters only Att's own regularity, as in the limit.

**Corollary L-fwd (PROVED).** For every l, K^n_l → K^∞_l in probability. *Proof.* Induction: K^n_{l+1} =
Φ(K^n_l) + M_l, E[M_l | F_l] = 0, E[M_l,ab² | F_l] ≤ c(K^n_l)/n with c continuous (Wishart / χ²_64 moments, |A C Aᵀ|
≤ 1), K^n_l tight, so M_l → 0 in probability; Φ is continuous at K^∞_l: N where diag > 0 (K^∞_aa ≥ 1), G a power
series on [−1, 1], Att by dominated convergence (|F| ≤ 1, C ↦ C^{1/2} continuous, A continuous off the null set
{q_t = 0 or k_t = 0}). Continuous mapping. ∎

**Lemma W2 (readout; SKETCH, missing step named).** Given (F_l, O), the coordinate rows of the increment Y are i.i.d.
N(0, S) and independent of X's rows, and the embedding's coordinate rows are i.i.d. N(0, K_0). So by induction the
empirical measure of the 64-vectors z_{·i} converges to N(0, K~∞) (in W2, in probability), the claim "Gaussian
across token columns" of Theorem R(b). Missing step: the triangular-array lemma "emp(x_i) → μ and S_n → S in
probability, g_i i.i.d. N(0, S_n) independent of x ⇒ emp(x_i + g_i) → μ ⊛ N(0, S)" (routine LLN). Then out.weight's
first-step statistic is (1/n) Σ_i φ_p(z_{·i}) with φ_p(z) = sign(Σ_t (p_tc − y_tc) z_t) z_a; p → 1/K (logits vanish
under the μP readout init, Assumption (C) of theorem1 §4) and sign's discontinuity set is null under the Gaussian
limit (lᵀK~l > 0), so a_n → a_∞ by portmanteau plus |φ| ≤ |z_a|. Adam ε: theorem1 §4.

**Measured (NUMERICAL, `finite_rate.log`; fresh seeds, the referee's `finite.py` set-up).** Bias of
S_HS = Σ_{u≥15} K~[Hu, S·] (limit 4.3452, two N = 4e5 recursions agree to 1e-3) and of the mean off-diagonal K~_SS
(limit 0.17813): n = 256: +1.00 ± 0.39, −2.0e-3 ± 0.8e-3; 512: +1.04 ± 0.41, −1.6e-3 ± 0.9e-3; 1024: −0.30 ± 0.39,
−0.8e-3 ± 0.9e-3; 2048: −0.73 ± 0.54, −1.6e-3 ± 1.1e-3. The per-seed sd falls like n^-1/2 (15.3, 11.6, 7.9, 5.9),
the bias is not resolved at any n: **the referee's "9.6e-4 → 1.2e-4" is noise** (its n = 1024 sum excess 0.52
vs mine −0.30 ± 0.39), so no rate can be read off. S_SS: a 1/n fit (β = −0.60 ± 0.19, χ² 1.9 / 3) and a constant
(χ² 1.0 / 3) both fit; the constant is excluded by Corollary L-fwd, not by the data.

**Conjecture W (for a prover).** Under Lemma W1's hypotheses, for every id pattern and every n ≥ 256 divisible by
256: |E K~^n − K~^∞|_max ≤ c_K/n, and |E a^n_out − a^∞_out| ≤ c_a/n, with c_K = ½ Σ_l Λ_l H_l v_l, where
v_l = sup over the reachable set of n·E[|M_l|_max² | F_l] (explicit from W1's variance formula: χ²_64 / Wishart
moments up to order 4, E silu⁴), H_l a bound on the second derivative of Φ (N: closed form on diag ≥ 1; G: g''
majorant Σ (k+1)k a_k² x^{k−1}; Att: gap 2's Z2 with marginal-only moments, valid for every correlation matrix),
Λ_l the Lipschitz constant of the continuation (gap 1's Z / A2 constants). Routine: W1, the variance constants, the
induction E[e_{l+1}] = DΦ[E e_l] + O(E|e_l|²). Hard: global (not tube) second-derivative bounds of Att for all
correlation matrices with constants small enough to be useful (A2's 15.55 per layer would give c_K ≈ 1e4-1e6,
vacuous at n ≤ 4096; ESTIMATE), tails of K^n off a neighbourhood (K^n is unbounded), and for a_n the coupling of p
to W_out and the leave-free W2 lemma. Not needed for κ_∞ (the engine's κ is the limit); needed only to say anything
certified about the finite proxy.

## 4. Ranking

Criteria: (1) blocks a certified κ for cross-architecture transfer, (2) Monte Carlo groups saved, (3) proof risk.

1. **MV (§2.1).** (1) Not a blocker in principle (the box method is valid), but at the box's cost the full
   E[a] needs 1024 j = 1 patterns x (4 x 4e5 kernel + 3 x 21240 Z groups) ≈ 1024 x 13.7 h, plus strata j = 2, 3:
   unaffordable in practice. (2) Pooling turns per-pattern errors (adding linearly) into one interval (÷32 on the
   variance term, ÷1024 on the range term), drops Z and θ from the first order, and the realised second-order term
   is 3e-6..3e-4 of the first: N ≈ 1e4-4e4 per pattern and layer for 0.05% of the stratum mean (ESTIMATE), i.e.
   10-40x fewer kernel groups and no Z groups at first order. (3) Low: the identity is proved; the remainder needs
   gap 2's Z2 (being proved now) plus closed-form D²N, D²G, D²f and an adjoint enclosure.
2. **GDN/KDA.** (1) The only hard blocker: no hybrid κ, no cross-architecture ratio. (2) None by itself. (3) High
   in the box method (first-order Z for the delta rule with log-in-ε rows, unbounded summands); MV lowers it: the
   first order needs only bounded forward samples (Ψ ∈ (−1, 1)) and autodiff gradients, the tube bound moves to
   second order where crude constants (the TV/χ² route L8, "exactly right as the second-order coverage") suffice.
   Hence do it on top of MV.
3. **Finite-width remainder.** (1) Not a blocker: κ is defined as X_∞; only the qualitative Theorem L matters, and
   its forward half is now PROVED (W1 + Corollary), its readout half a routine sketch (W2). (2) None. (3) The
   quantitative 1/n bound is high-risk and probably vacuous with available constants; the bias is not even
   measurable at feasible seed counts.
