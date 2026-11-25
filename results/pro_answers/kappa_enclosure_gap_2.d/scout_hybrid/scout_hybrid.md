# scout_hybrid: what a certified kappa enclosure needs for the GDN / KDA hybrids

Worker `scout-hybrid`, branch `claude/kappa-gap2-swarm` (HEAD `52dae69`). Scripts and logs in this directory
(`mixer.py` is the shared numpy head; every script runs from the repo root, fixed seeds, one thread):
`contraction.py/.log` (D1), `gate_factor.py/.log` (D2, D4), `price_check.py/.log` (D6), `lambda_moments.py/.log` (§4).
Earlier swarm (read-only copies in the scratchpad `ref/`): `forward_hybrid.md` (FH), `limit_direct.md` (LD).
Labels: **PROVED** (proof written here), **NUMERICAL** (executed, log kept), **CODE-READING** (file:line at HEAD),
**OPEN**.

## 0. Recommendation (ranked)

1. **(c) structural facts first.** For the hybrids two missing facts decide whether an enclosure is possible at all:
   D8 (small-ball law of the delta head's output statistic ms_t) and D10 (eps-uniform integration along its singular
   direction). Without them no bounded-range sampled Z exists at positions 0–2 of each row, E Z² carries a factor up
   to 9e3, and a second-order (G2-type) bound carries 1e8–5e9 (§4). For dense, the corresponding fact is gap 2 itself.
2. **(a) only the tube-free parts now:** settle H0 (KDA's f_down law; code reading), and certify hybrid layer 0
   (C = N(K_0) exact, e = 0) with D2/D3 + Maurer–Pontil. This is cheap (bounded summands, about 15x a dense layer's
   samples) and is the only hybrid layer that needs no tube. The full hybrid enclosure waits for (c).
3. **(b) finite-width remainder last:** no route is known (P112: local analyticity cannot certify it), and it hurts
   dense more than the hybrids (head multiplicity m = 4 against dense's KV group m = 1, FH Lemma 2.1).

## 1. The object

**Model (CODE-READING).** Pattern (gdn, gdn, gdn, attention) or (kda x3, attention), depth 4 (`plan.py:29-33`).
Delta block (`llama.py:61-97`): per head (64 channels), q, k = `F.normalize(silu(short_conv(W z)))` (`:86-87`,
clamp 1e-12), v = `silu(short_conv(W z))` (`:88`), taps `randn/2` (`:71`), β = σ(b_proj z) (`:89`), decay
`bounded_decay(logit + decay_bias)`, `decay_bias` a constant −4 (`:22, :79`; "read as constructed" `:63-64`),
logit = a_proj z (GDN, one per head, `:93`) or f_up(f_down z) (KDA, one per key channel, `:91`);
o = `rms_norm(delta_rule(...), eps=1e-6)` (`:94-95`, `:26`); gate σ(g_proj z) per channel (`:96`); `wo` (`:97`).
Scan `torch_ops.py:48-57`: S ← Diag(α_t)S; S ← (I − β_t k_t k_tᵀ)S + β_t k_t v_tᵀ; o_t = S_tᵀ q_t.
bounded_decay = min(exp(−5σ(x)), 1 − 2^-24) (`activations.py:86-87, 149-167`). Conv: causal, per batch row
(`shortconv.py:275-285`), so both delta scans and convs act within a row, as attention does.

**The recursion (PROVED as an identification given FH Theorem 1, which is proved there for the Gaussian network).**
With C = N(K) (64 x 64, two rows of 32), per head:
rows q~_c, k~_c, v~_c (c ∈ [64]), b~, a~ (GDN) ∈ R^64, i.i.d. N(0, C): **R = 194 copies (GDN), 193 (KDA)**;
taps w^q, w^k, w^v ∈ R^{64x4} i.i.d. N(0, 1/4), independent of C. Per row and channel
u_t = Σ_{j<4, t−j in row} w[c, j] x~_c[t−j]; q_t = silu(u^q_t)/|silu(u^q_t)|, k_t likewise, v_t = silu(u^v_t);
β_t = σ(b~_t); α_t = exp(−5σ(a~_t − 4)) (GDN), α_t ≡ α_0 = exp(−5σ(−4)) = 0.913994 (KDA, under H0);
M_t = (I − β_t k_t k_tᵀ) Diag(α_t), S_t = M_t S_{t−1} + β_t k_t v_tᵀ, o_t = S_tᵀ q_t,
ô_t = o_t / √(|o_t|²/64 + 10⁻⁶), ω_st = ô_s·ô_t / 64. Then

    K_(2l+1) = K_(2l) + Δ(N(K_(2l)))  (l = 0, 1, 2),     K_7 = K_6 + Att(N(K_6)),     SwiGLU steps unchanged,
    Δ(C) = κ_σ(C) ∘ Ω(C),   Ω(C) = E_C ω,   κ_σ(c) = E[σ(Z_1)σ(Z_2)], corr(Z_1, Z_2) = c   (entrywise, D2).

- **What plays A.** o = W V with W_ts = β_s q_tᵀ Φ(t, s) k_s, Φ(t, s) = M_t ⋯ M_{s+1} (D1): causal, signed,
  |W_ts| ≤ β_s < 1, rows not normalised (Σ_s |W_ts| up to t + 1). W is the same for all 64 value channels.
- **Integrated exactly:** `wo` (gives the Gram form, as in dense) and the gate (Hadamard factor κ_σ, D2).
- **Sampled:** q, k, v, β, a rows and the taps. The value does **not** integrate: without the output RMSNorm
  E[ω | W] = (W M_v(C) Wᵀ)_st exactly (D7), the dense-style explicit part; the RMSNorm couples v with W.
- **KDA (H0, CODE-READING, not confirmed in `tp/` at HEAD).** f_down gets an output-like rule (`PROTOCOL.md:59-62`),
  so its output vanishes in the limit and KDA = GDN with constant decay α_0 (FH Prop 1.2, at 36fae2e). LD:14-15 says
  master's limit law then drew `decay_bias` ~ N(0, 1); the model now reads it as constructed (−4). Either way the
  form above holds (a random bias is a C-free per-head variable).

**Gram-alone.** The earlier report does **not** say the hybrid limit fails to be a function of the Gram: FH Theorem 1
says one mixer enters the stream only through the head average G^, whose law given Σ is a function of Σ.
`e2_gram_dependence` checks smoothness of Γ(Σ(ρ)) in one entry and in eps (Γ_00 flat in ρ; Γ_01 slope 0.053 / 0.054
at eps 1e-6 / 1e-30); it shows no Gram-insufficiency. Two things do fail: (i) **block preservation** (FH Prop 1.6,
D4 here): a block-diagonal C maps to a Δ with a nonzero cross block, so dense's A0(c) and Theorem Z fail;
(ii) **Gram-sufficiency for KDA if f_down's output is O(1)** (FH Prop 1.4; at the model's own width the logit
variance is 1/r). Then every KDA layer has a shared h = f_down z (64 x T, rows N(0, C)), logits i.i.d. N(0, hᵀh/64)
given h, and the limit is K_(2l+1) = K_(2l) + Δ(N(K_(2l)); h_l): a random recursion. Theorem 1 would hold only
conditionally on (h_0, h_1, h_2), and E[a], E[b] need an outer integral over 3·64·64 Gaussians before the ratio.
This is why H0 must be settled before anything is built for KDA.

## 2. What carries over from the attention enclosure

| ingredient | verdict |
|---|---|
| (i) bounded summands for MP | **carries over, better.** Y_st = κ_σ(C^_st) ω_st ∈ [−κ_σ(C^_st), κ_σ(C^_st)], diagonal in [0, κ_σ(1)), κ_σ(1) = 0.293379 (D3). The delta-rule output is not polynomial in the keys in any harmful way: every transition is a contraction (D1), and the output norm caps ω anyway. Range 2κ ≤ 0.587 (dense W ≤ 1), but signed. Entry sd (C = I): off-diagonal 0.0585 vs dense 0.015 (LD), diagonal 0.0055 (NUMERICAL, `gate_factor.log`) |
| (ii) Price form | **carries over with change**: no explicit part except κ'_σ∘δ∘Ω (constant E σ'² = 0.0448); the value moves into the law part (D7); 194 rows instead of 320; conv windows let one input position reach 4 consecutive outputs. Singular sets: q/k normalisation (codim 64, clamp localised, FH Lemma 3.2), cap (prob 2.4e-46, C-free); the output RMSNorm is smooth for eps > 0 but its eps→0 singular set {o_t = 0} has codimension min(t+1, 64) in W's row (1 at t = 0: a smoothed sign). Price identity NUMERICAL (`price_check.log`) |
| (iii) pathwise bounds, moment orders | **breaks.** Σ_s A_us = 1 has no analogue: |W_ts| ≤ β_s, |∂_{k_r} W_ts| ≤ 2β_rβ_s, |∂_{q_t} W_ts| ≤ β_s (D1), but ô_t's derivatives carry |∂o_t|/√(ms_t + eps), unbounded on {o_t ≈ 0} except through eps. Moments of (ms_t + eps)^-p are eps-uniform only for p < (t+1)/2 (FH 3.3(c), heuristic for t ≥ 1). First-order Z needs p = 1 (≤ 2 derivatives on ô_t), E Z² p = 2, second order p = 2, E Z2² p = 4: eps-uniform only from t ≥ 8. Dense: inverse χ²_64 norms, all p < 32 |
| (iv) chi-square transfer | **carries over, better per copy**: θ² = exp(R α²/(2(1 − α²))) − 1 with R = 194 (GDN) / 193 (KDA), exponent 97 vs dense 160 (D5; gates integrated, taps C-free). But α = \|e\|_F/λ_min sees the full cross block of e (Theorem Z fails), so α is larger at equal entry radii |
| (v) positivity / monotonicity | **carries over with change.** Δ PSD with Δ_tt ≥ 0, so K_aa ≥ 1 + m E silu² holds; but entrywise K ≥ 0 (A0(a)) is not guaranteed (Ω_01 = −0.004 at C_01 = −0.4, FH e2; sign at C ≥ 0 OPEN). The normaliser box then uses corners with the sign split (D3(c)); the attention summand range becomes [min, max] of C over the causal rectangle. κ_σ is monotone (D2), so its box is exact. A0(b) (within-row blocks universal) holds; A0(c) and Theorem Z fail (D4) |

## 3. Lemmas, in blocking order

Setting for all: one head as in §1, C a 64 x 64 correlation matrix with λ_min(C) > 0, block structure over the two
rows S = 0..31, H = 32..63 (all maps act within a row; taps shared by both rows).

**H0 (CODE-READING, OPEN for the engine's limit law).** In the kappa limit law, KDA's f_down output vanishes
(rule output-like) and decay_bias is a C-free constant (−4) or C-free random. Blocks everything KDA-specific.

**D1 (contraction). PROVED.** For |k_r| = 1, β_r ∈ [0, 1], α_r ∈ [0, 1]^64: ‖M_r‖ ≤ 1, ‖Φ(t, s)‖ ≤ 1, the scan
equals o_t = Σ_{s≤t} W_ts v_s, |W_ts| ≤ β_s, |o_t| ≤ Σ_s β_s|v_s|; for a tangent dk at k_r (s < r ≤ t)
|∂_{k_r} W_ts[dk]| ≤ 2β_rβ_s|dk|, |∂_{k_s} W_ts[dk]| ≤ β_s|dk|, |∂_{q_t} W_ts[dq]| ≤ β_s|dq|; M_r is quadratic in k_r.
*Proof.* I − βkkᵀ is symmetric with eigenvalues 1 (on k^⊥) and 1 − β ∈ [0, 1]; Diag(α) has norm max α ≤ 1; norms
multiply. The code's step is S ← (I − β_t k_t k_tᵀ)Diag(α_t)S + β_t k_t v_tᵀ (`torch_ops.py:50-56`), so by induction
S_t = Σ_s Φ(t, s) β_s k_s v_sᵀ and o_t = S_tᵀ q_t = Σ_s β_s (q_tᵀΦ(t, s)k_s) v_s; Cauchy–Schwarz gives
|W_ts| ≤ β_s|q_t||k_s|. ∂M_r[dk] = −β_r(dk k_rᵀ + k_r dkᵀ)Diag(α_r) has norm ≤ 2β_r|dk|, and the other factors are
contractions. ∎ *Check (NUMERICAL, `contraction.log`, 2 x 64 x 2 heads, T = 32):* unrolled vs `delta_rule`
7.8e-16 (GDN) / 8.9e-16 (KDA); max |W|/β 0.76 / 0.82; max ‖Φ‖ 1.000; max |o_t| / Σβ|v| 0.62.

**D2 (gate integration). PROVED; constants NUMERICAL.** Let Ψ_st = (1/64)Σ_c σ(g~_c[s])σ(g~_c[t]) ô_s[c]ô_t[c]
with g~_c i.i.d. N(0, C) independent of the rest. Then E[Ψ | rest] = κ_σ(C) ∘ ω with
κ_σ(c) = Σ_k b_k² c^k, b_k = E[σ(Z)He_k(Z)]/√k!, b_0 = 1/2, b_2j = 0 (j ≥ 1). Hence κ_σ(−c) = 1/2 − κ_σ(c),
κ_σ is increasing on [−1, 1] with values in [κ_σ(−1), κ_σ(1)] = [1/2 − E σ², E σ²], 0 ≤ κ'_σ ≤ κ'_σ(1) = E σ'(Z)²,
and κ_σ(C) (entrywise) is PSD for C PSD.
*Proof.* Per channel, (g~_c[s], g~_c[t]) is standard bivariate normal with correlation C_st, independent of ô;
channels are i.i.d. Mehler's formula gives E σ(Z_1)σ(Z_2) = Σ b_k² c^k. σ − 1/2 is odd, so its even Hermite
coefficients vanish and b_0 = E σ = 1/2; κ_σ − 1/4 is then odd in c, and κ'_σ(c) = Σ_{k odd} k b_k² c^{k−1} ≥ 0 is
even and increasing in |c|, so κ'_σ ≤ κ'_σ(1) = Σ k b_k² = E σ'(Z)² (σ' has coefficients √(k+1) b_{k+1}).
κ_σ(C) = Σ_k b_k² C^{∘k} (C^{∘0} the all-ones matrix), a nonnegative combination of Hadamard powers, PSD by Schur. ∎
*Numbers (NUMERICAL, 200-point Gauss–Hermite, `gate_factor.log`):* E σ² = 0.293379036, κ_σ(−1) = 0.206621009,
κ_σ(0) = 0.25, E σ'² = 0.044836241, max |b_2j| = 3e-16, series vs 2-D quadrature 1.1e-16. A certified enclosure of
b_k² and the tail is a G3a-type task (σ is analytic in |Im z| < π): OPEN, routine. MC: mean of κ∘ω vs mean of the
sampled-gate Ψ, max |z| = 2.62 over 1024 entries (30000 heads).

**D3 (summand range, increment split, box). PROVED.** (a) |ω_st| ≤ √(m_s m_t) < 1 with m_t = ms_t/(ms_t + eps), so
Y_st := κ_σ(C^_st)ω_st ∈ [−κ_σ(C^_st), κ_σ(C^_st)], Y_tt ∈ [0, E σ²), and Δ(C) is PSD with 0 ≤ Δ_tt < E σ² and
|Δ_st| ≤ κ_σ(C_st) √(Ω_ss Ω_tt).
(b) For correlation matrices C, C': |Δ(C') − Δ(C)|_st ≤ E σ'² |C' − C|_st + κ_σ(C_st) |Ω(C') − Ω(C)|_st.
(c) On a box [Kl, Ku] with Kl_aa > 0, N_ab = K_ab/√(K_aa K_bb) attains its extremes at corners: increasing in K_ab;
for fixed K_ab, nonincreasing in K_aa, K_bb if K_ab ≥ 0 and nondecreasing if K_ab ≤ 0.
*Proof.* (a) |ô_t|² = 64 m_t; Cauchy–Schwarz; Δ = κ_σ(C) ∘ Ω with both factors PSD (D2; Ω = E[ÔᵀÔ]/64) is PSD by
Schur. (b) Δ(C') − Δ(C) = (κ_σ(C') − κ_σ(C)) ∘ Ω(C') + κ_σ(C) ∘ (Ω(C') − Ω(C)), |Ω| ≤ 1, D2's Lipschitz bound.
(c) Monotone in each variable separately on the box, with the sign of K_ab fixed or split at 0. ∎
So the law part of a delta block enters the stream with weight ≤ 0.2934 and the explicit part with 0.0448 (dense: 1).

**D4 (block structure). PROVED; size NUMERICAL.** (a) Δ(C)_SS depends only on C_SS (the S-row block of ω reads the
S-row Gaussians, law N(0, C_SS)^⊗R, and C-free taps). (b) If C_SH = 0: Δ_{s,t'} = (1/4)(1/64)Σ_c E_w[μ_s[c](w)
μ_t'[c](w)], μ_t(w) = E[ô_t | taps w]; if moreover C_SS = C_HH and s, t' have the same in-row index, Δ_{s,t'} ≥ 0.
*Proof.* (a) as stated. (b) κ_σ(0) = (E σ)² = 1/4; given the shared taps the two rows' Gaussians are independent, so
E[ô_s[c]ô_t'[c] | w] = μ_s[c]μ_t'[c]; equal within-row laws give μ_s = μ_t'. ∎
*NUMERICAL (`gate_factor.log`, C = I, rows of 16):* cross-block mean +0.04138 (se 2.7e-4), same-index entries
+0.0001, +0.0043, +0.0267, +0.0529, +0.0731 at in-row index 0, 1, 3, 7, 15 (matches FH's +0.0412). **Consequence:**
Theorem Z fails for the hybrids; every id pattern contributes, the all-distinct pattern K_0 = I (probability
P(j = 0) = 0.9607 at B = 1, K = 50304, LD Prop S) is one universal recursion carrying most of the mass, and the e boxes have a full
cross block.

**D5 (chi-square transfer). PROVED.** If X consists of R i.i.d. rows N(0, C) plus C-free variables, f ≥ 0 and
α = |C' − C|_F / λ_min(C) < 1, then E_{C'} f ≤ E_C f + θ √(E_C f²) with θ² = exp(R α²/(2(1 − α²))) − 1.
*Proof.* Whiten by C^{-1/2}; with b_i the eigenvalues of C^{-1/2}(C' − C)C^{-1/2} (Σ b_i² ≤ α², |b_i| ≤ α), one row
has 1 + χ² = Π_i (1 + b_i)^{-1}((1 − b_i)/(1 + b_i))^{-1/2} = Π_i (1 − b_i²)^{-1/2}; R rows give the R-th power, and
−log(1 − x) ≤ x/(1 − x). The C-free variables have the same law under both. E_{C'}f − E_C f = E_C[(L − 1)f] ≤
√χ² √(E_C f²). ∎ R = 194 (GDN), 193 (KDA); 258 if the gates are sampled; dense 320 (exponent 160, A3(b)).

**D6 (Price form for the delta head). PROVED given (H_int); (H_int) OPEN (argued below); NUMERICAL check.** Let ω̃ be
ω with the clamp replaced by exact normalisation and the cap removed. For symmetric δ with zero diagonal and
C_s = C + sδ ≻ 0 on [0, 1]:

    d/ds E_{C_s} ω̃_uv = E_{C_s} L_δ ω̃_uv,   L_δ = (1/2) Σ_{rows r} Σ_{a≠b} δ_ab ∂_{x_{r,a}} ∂_{x_{r,b}}   (taps fixed),
    J_Δ(C)[δ] = (κ'_σ(C) ∘ δ) ∘ Ω(C) + κ_σ(C) ∘ E_C L_δ ω̃.

(H_int): ω̃ is C² off N = {∃t: silu(u^q_t) = 0 or silu(u^k_t) = 0} and sup_s E_{C_s}|∇²ω̃| < ∞.
*Proof given (H_int).* Lemma A1's argument: ∂_{C_ab} φ_C = ∂_a∂_b φ_C for the Gaussian density (a ≠ b), integrate by
parts twice on the complement of an r-neighbourhood of N; ω̃ is bounded and its gradient is O(|y|^-1) near N, whose
codimension is 64 per (row block, t), so the boundary terms are O(r^62) → 0. The D2 part is the product rule. ∎
*Why (H_int) should hold:* |∇²ω̃| ≤ poly(|v|, |w|) eps^-1 (1 + |silu(u)|^-2), and |silu(u)| ∈ R^64 has 64
conditionally independent coordinates, each with P(|silu(u_c)| ≤ ρ | w) = O(ρ log(1/ρ)/√λ_min(C)). Not written out.
The value rows enter through o = WV only: ∂_{v~,a}∂_{v~,b} o_t is nonzero only for |a − b| ≤ 3 (silu'' inside one
conv window); all other v-row terms are the RMSNorm's curvature.
*NUMERICAL (`price_check.log`, reduced head: 4 channels, T = 5, C_ab = 0.5^|a−b|, δ = ±0.3; 3e5 FD / 5e4 Price
samples):* eps = 1e-2: max |z| = 1.93 over 15 entries, e.g. (4, 2): FD −0.0567, Price −0.0525, se 0.0094.
eps = 1e-6: max |z| = 2.28, but the Price integrand's sd is 46–79 (0.7–2.6 at eps = 1e-2) for derivatives of size
0.02–0.07: the second-derivative integrand is dominated by the normaliser (4 channels exaggerate this).

**D7 (what the output norm costs). PROVED.** Without the output RMSNorm (ω_st := o_s·o_t/64), conditionally on W
(i.e. on q, k, β, α rows and taps) the 64 value channels are i.i.d., v independent of W, so
E[ω | W] = W M_v(C) Wᵀ, M_v(C)_ab = E_{w ~ N(0, I/4)}[ E silu(U_a) silu(U_b) ], U ~ N(0, T_w C T_wᵀ)
(T_w the 4-tap Toeplitz matrix of the row). This is dense's explicit part (with C → M_v(C)); the RMSNorm
o/√(|o|²/64 + eps) is what puts the value into the sampled law part. ∎

**D8 (small ball of ms_t). OPEN.** For t ∈ {0..31} and λ_min(C) ≥ λ: P_C(ms_t ≤ x) ≤ c_t(λ) x^{(t+1)/2},
x ≤ x_0, with explicit c_t. At t = 0, ms_0 = β_0² c_0² |v_0|²/64, c_0 = q_0·k_0, so it reduces to a bound on the
density of c_0 at 0 (numerically 3.5, FH). Engine's Stated `DELTA_RULE_ROWS` for t ≥ 1. NUMERICAL:
P(ms_t ≤ 1e-6) = 0.0715, 0.0035, 1e-4, 0 (t = 0..3, 4e4 GDN heads, `lambda_moments.log`).

**D9 (first-order sampled bound Z_hyb, gap-1 analogue). OPEN; blocked by D8, and at t ≤ 2 by D10.** Gap 1 needs an
event G with P(G^c) ~ 1e-7 on which Z ≤ B moderate. On {ms_0 < m} the pathwise bound is set by eps, and
P(ms_0 < m) ≈ 0.0715 (m/1e-6)^{1/2} (slope 1/2, FH) is ≤ 1e-7 only for m ≤ 2e-18 ≪ eps; likewise m ≤ 3e-11 at t = 1
(slope 1) and m ≤ 1e-8 at t = 2 (slope 3/2). So at positions 0–2 every such G leaves B at the eps scale
(|∂ô_t| ≤ 2(t + 1) max_s|v_s| / √eps ~ 1e4–3e5 with |v| ~ 5, before the 1/|silu(u)| factors of the q / k norms), so
Z's range is 1e8ρ or more against E Z of order ρ, and Maurer–Pontil's range term needs N beyond 1e10. (Heuristic: uses
the slopes, not D8.)

**D10 (eps-uniform integration along the singular direction). OPEN; the key structural fact.** At t = 0,
ô_0 = χ_eps(x) v_0/ρ_0, χ_eps(x) = x/√(x² + eps), x = β_0 c_0 ρ_0 (FH 3.3(a), proved there). A bound
|E[φ χ_eps^(j)(x)]| ≤ ‖∂^{j−1}(φ p_{x|rest})‖_{L¹} uniform in eps, from j − 1 integrations by parts against the
conditional density of x, would replace Λ_{0,j} by O(1); for t ≥ 1 the same with the (t+1)-dimensional coefficient
vector of q_t. Needs a lower bound with negative moments on the Malliavin covariance of c_0 (FH §4, "single missing
estimate").

**D11 (second-order coverage, G2 analogue). OPEN.** h = L_δ²ω + 2L_δ(...) puts ≤ 4 derivatives on ô_t (t ≥ 1),
≤ 2 at t = 0; E Z2² then carries Λ_{t,8} (t ≥ 1), eps-uniform only for t ≥ 8 (given D8's rate).

## 4. Cost and value

Normaliser inflation Λ_{t,j} = E[(E ms_t/(ms_t + eps))^{j/2}] (NUMERICAL, `lambda_moments.log`, C = I, 4e4 heads;
j = 8 sample-limited, order of magnitude only):

| t | 0 | 1 | 2 | 3 | 4 | 8 | 16 | 31 |
|---|---|---|---|---|---|---|---|---|
| GDN j = 2 (E Z, t ≥ 1) | 41.2 | 18.3 | 9.1 | 6.1 | 4.6 | 2.8 | 2.4 | 2.3 |
| GDN j = 4 (E Z², t ≥ 1; E Z2) | 9.1e3 | 5.2e3 | 1.4e3 | 941 | 264 | 31 | 28 | 19 |
| GDN j = 8 (E Z2², t ≥ 1) | 9.4e8 | 3.0e9 | 1.2e9 | 5.4e9 | 1.1e8 | 1.4e5 | 1.2e6 | 5.6e4 |
| KDA j = 4 | 9.0e3 | 4.6e3 | 1.3e3 | 262 | 109 | 16 | 6.6 | 5.4 |

(t = 0 receives half the derivatives: E Z ~ Λ_{0,1} = 4.3, E Z² ~ 41, E Z2² ~ 9e3.) Dense's χ²_64 analogue: 1.03–1.2.

Rough cost relative to dense (heuristic, from the numbers above):
- **Mean Att^ → Δ^:** per delta layer about 15x dense's samples (off-diagonal entry sd 0.0585 vs 0.015, equal range
  order), similar per-sample cost (one 32-step 64x64 scan per row vs four 32x32 softmax heads). Three delta + one
  attention layer: about 10x dense in total. Layer 0 needs nothing else.
- **Tube z (layers 1, 2 and the attention layer 3):** dense's Z is closed form in A, g, D. The hybrid's needs the
  mixed Hessian blocks of ω in 194 rows over position pairs: about 194·32 forward tangents per row for first
  derivatives and up to 194·32²/2 second-order tangents, each a scan: 1e2–1e4x dense per sample; E Z² is inflated
  by Λ_{t,4} (to 9e3), and positions 0–2 have no feasible bounded-range certificate (D9). Second order: Λ_{t,8}
  1e8–5e9.
- **Strata:** cheaper than dense. Theorem Z fails, so the all-distinct pattern (0.9607) is one recursion with no
  coincidence enumeration; the 0.039 remainder needs the j = 1 classes or the a-priori bound.
- **Chi-square:** exponent 97 vs 160 per unit α², but α grows with the full cross block of e.

Value judgement. The arm (d) pairs (dense against gdn / kda) need hybrid kappas eventually, so (a) is necessary.
It is premature now: (1) KDA's object is not even fixed until H0 is settled. (2) At the model's eps every hybrid tube
bound built from Price + sampling is dominated by the output RMSNorm at the first positions: the earlier e2 shows the
true derivatives are O(0.05–0.2) and eps-insensitive, while the pathwise integrands inflate by 1e1–1e9. The gap is
proof technique (D8, D10), not the mixer. (3) Those facts are also what (b) would need for the hybrids'
head-average composition (FH §5: 3 to 6.5 orders at third order), so (c) feeds both. (c) therefore comes first.
For dense, gap 2's linear coverage is the analogous structural fact (4e7 groups for θ ≤ 0.1 today). (b) stays last:
no certificate route is known at any feasible width, and the hybrids are not its weak side (m = 4 vs 1).

## 5. Not verified

- H0 in `tensor_engine/tp/` at HEAD (f_down's limit-law std; decay_bias's law in the limit).
- (H_int) written out; certified b_k² enclosure; D8, D9, D10, D11.
- All numerics are at C = I or a banded C on short rows; deeper-layer Grams (common mode, causal correlations) were
  not sampled. Λ_{t,8} is sample-limited. The Price check uses a 4-channel head.
- The sign of Ω's off-diagonal at C ≥ 0 (needed only to know whether the signed box of D3(c) is ever active).
