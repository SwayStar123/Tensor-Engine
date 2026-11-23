# R4 (O7): joint rows. Theory, kernels, checks

Labels: [proved] / [heuristic] / [numerical]. c = 2/π. Nothing fitted. Scripts and logs are in this directory.

## 0. Setup
- θ: every trained entry. Z ∈ R^{P×V} the batch logits, ψ_θ = ∂Z/∂θ, e = ∂L/∂Z, G_θ = ⟨e, ψ_θ⟩, u_θ = sign G_θ.
- Sign step Δθ = −η_θ u_θ. First order: δZ = −Σ_g η_g f_g, f_g = 𝒥_g[sign G_g] = Σ_{θ∈g} ψ_θ u_θ.
- Metric M: Frobenius (M = I) or the softmax curvature H(π) = ⊕_p (diag π − ππᵀ), π the unigram table.
- Matrix group (m × n, y = W x at the P uses): ψ_ij = 𝒥_i ξ_j, ξ_j ∈ R^P column j of the input, 𝒥_i : R^P → R^{P×V} the
  Jacobian of the logits to output coordinate i. G_ij = d_i·ξ_j, d_i = 𝒥_iᵀ e. Token-indexed embedding, gains and the
  head fit the same form (exchangeable axis = stream coordinate; a gain is a 1 × n group).
- Engine arm as rendered (`groups_dense.out`, `groups_kda.out`): embedding std 1, lr 1; hidden std (3 fan_in)^-1/2,
  lr ν/n, ν = 256; head std σ0 ν/n, σ0² = 1/768, lr ν/n; `f_down` std σ0 ν/n, lr ν/n; `f_up` std (3 m_d)^-1/2, lr 1;
  gains lr 1. η below is the base lr.

## 1. Theorems

**J0 [proved, exact identity].** ‖δZ⁽¹⁾‖²_M = Σ_{g,g'} η_g η_g' K_gg', K_gg' = ⟨f_g, f_g'⟩_M. No expectation, no premise.
Dropped: ½ D²Z[Δθ, Δθ] and higher. For Z = U h it contains the bilinear term δU δh exactly; its size relative to the
head's own first-order term is rms(δh)/rms(h) = η·ρ_s^{1/2}, ρ_s^{1/2} = rms(δh_L)/η ≈ 115–125 at CPU shape (§4), so first
order needs η ≪ 2^-7. Executed check in §4.4.

**J1 [proved] Entry law.** For jointly Gaussian (G_θ, G_θ') with means zσ, z'σ' and correlation ρ:
E u_θ = erf(z/√2); for z = z' = 0, E u_θ u_θ' = c·asin ρ (Sheppard). Linearising (c ρ) loses up to a factor π/2 at |ρ| = 1.
Round 1's joint law dropped both the mean and asin: that is its 1.4–3.3× failure (§3).

**J2 [proved] Joint law under private Gaussian columns.** Premise A: there is a σ-field 𝔉 with (i) every 𝒥^g_i (hence
d^g_i) 𝔉-measurable; (ii) given 𝔉, the columns ξ^g_1..ξ^g_n of a family are iid N(μ_g, S_g); (iii) families are
independent given 𝔉. A family = the groups reading one input (wq, wk, wv; w1, w3; every other group alone).
Let z_i = d_i·μ/σ_i, σ_i² = d_iᵀ S d_i, d̂_i = d_i/σ_i, and

    a_i = E[ξ sign(d_i·ξ)] = μ erf(z_i/√2) + √c e^{−z_i²/2} S d̂_i                       (Stein)
    m_g = E[f_g | 𝔉] = n_g Σ_i 𝒥_i a_i
    Ξ_ii' = E[ξ ξᵀ sign(d_i·ξ) sign(d_i'·ξ)]
          = c asin(ρ) S + c (1−ρ²)^-1/2 S[d̂_i d̂_i'ᵀ + d̂_i' d̂_iᵀ − ρ(d̂_i d̂_iᵀ + d̂_i' d̂_i'ᵀ)]S     (μ = 0; ρ = d̂_iᵀ S d̂_i')

Then

    E[K_gg' | 𝔉] = ⟨m_g, m_g'⟩_M                                                  different families (exact)
    E[K_gg' | 𝔉] = (1 − 1/n)⟨m_g, m_g'⟩_M + n Σ_{i∈g, i'∈g'} tr(𝒥_iᵀ M 𝒥_i' Ξ_ii')      same family (incl. g = g')
    E[‖δZ⁽¹⁾‖²_M | 𝔉] = ‖Σ_g η_g m_g‖²_M + Σ_fam v_fam,
    v_fam = n Σ_{i,i'∈fam} η_i η_i' [tr(𝒥_iᵀ M 𝒥_i' Ξ_ii') − a_iᵀ 𝒥_iᵀ M 𝒥_i' a_i'] ≥ 0.

Proof. f_g = Σ_j Y_j, Y_j = Σ_i 𝒥_i ξ_j sign(d_i·ξ_j), iid given 𝔉. Different families are independent, so the cross
term is the product of means. In a family the j ≠ j' terms give ⟨EY, EY'⟩ and the j = j' terms E⟨Y, Y'⟩ = Σ tr(𝒥ᵀM𝒥'Ξ).
a_i and Ξ are Gaussian integrals (Stein; bivariate orthant, as round 1's T3.3, MC there). v_fam is n times a variance. ∎

**Kernels that suffice [proved by the formula].** Per family: μ_g, S_g. Per group: the cotangent rows d_i. Per pair of
groups: the backward cross Gram B^{gg'}_{ii'} = 𝒥^g_iᵀ M 𝒥^{g'}_{i'} (P × P per row pair). It enters contracted with
a_i a_i'ᵀ for every pair (the scalar ⟨m_g, m_g'⟩) and with Ξ_ii' only inside a family. Nothing else enters.

**What vanishes.**
- [proved under A] Fluctuation cross terms between families vanish in expectation, not per sample.
- [proved] Mean cross terms do not vanish. ⟨m_g, e⟩ = −E[‖G_g‖₁ | 𝔉] < 0 for every group (T3.0), so in Frobenius
  ⟨m_g, m_g'⟩ = E‖G_g‖₁ E‖G_g'‖₁/‖e‖² + ⟨m_g^⊥, m_g'^⊥⟩: the e-part is always positive, the rest has no sign constraint
  (two PSD kernels K̃, K̃' with K̃e = e + w, K̃'e = e − βw, w ⊥ e, give ‖e‖² − β‖w‖² < 0 for large β). No cross term
  vanishes exactly. Measured: every sizeable pair cosine is positive (§4.2).
- [proved under A] Inside a family the same-column term adds n Σ tr(𝒥ᵀM𝒥'(Ξ − a a'ᵀ)), of relative order 1/n.
- [heuristic] Groups that share the stream index (embedding, `wo`, `w2` rows; readers' columns) are not private
  families: the embedding step is 𝔉-measurable. The product-of-means form is then exact only up to the Bussgang
  residual's correlation with the normalised mean, O(1/P_eff). Measured inside the pair table (§4.2).

**Centred inputs in the Llama [proved].** Every matrix input of the dense Llama at init has μ = 0: the init law is
invariant under flipping the sign of one stream coordinate (embedding column, the readers' column, the writers' row),
of one SwiGLU unit's `w3` row with `w2` column, and of one value channel. So the mean term is absent there. It is
present for a relu/sigmoid-gated or biased input (the hybrids' gate products; the referee's toy).

**Estimator form used in every check.** Along the group's exchangeable axis (row mean ḡ_i, sd σ_i, z_i = ḡ_i/σ_i):

    Û_ij = erf(z_i/√2) + √c e^{−z_i²/2} (G_ij − ḡ_i)/σ_i,          t_g = 𝒥_g[Û_g]        (one JVP per group)
    virtual column w = g_c + 1/√n (g_c a centred Gaussian n-vector scaled to |g_c|² = n − 1):
    𝒱_fam = E_w ‖𝒥[sign(G w) wᵀ]‖²_M,   𝒱̂_fam = E_w ‖𝒥[û(G w) wᵀ]‖²_M
    (★)   E‖Σ_g η_g f_g‖²_M = ‖Σ_g η_g t_g‖²_M + Σ_fam (𝒱_fam − 𝒱̂_fam)

[proved under A up to O(1/n): the sample Gram replaces S inside 𝒱 − 𝒱̂ only]. E_w 𝒥[sign(Gw)wᵀ] = t/√n·√n exactly
reproduces a_i (E[sign(G_i·w) w] = √c G_i/|G_i|). A 1 × n group (a gain) uses the entry as its unit:
correction Σ_j ‖ψ_j‖²(1 − û_j²) by Rademacher probes. Pair terms: K_gg' ≈ ⟨t_g, t_g'⟩ + the family's shared-column part.

**Gain-exact variant [heuristic].** Replace √c e^{−z²/2} by the row's own Bussgang gain b_i = mean_j|G_ij − ḡ_i|/σ_i. For
centred rows ⟨Û_i, G_i⟩ = ‖G_i‖₁: the tangent keeps the aligned gain row by row, so −⟨e, Σ η t⟩ = Σ η ‖G‖₁ exactly.
For Gaussian rows b = √c. Measured b: §4.3.

## 2. Leading-order closed form of the Llama's joint row at init

Premises (each checkable): L1 zero branch share (stream = token embedding; the branches are 0.2–1.1% of it); L2 uniform
softmax in e (logit sd 9.24/√n: 0.58 at 256, 0.2 at 2048); L3 Gaussian head rows; L4 distinct tokens orthogonal;
L5 ‖D_i‖ self-averaging (ratio of expectations; 8% on P_s at the demo batch). All of §2 is [heuristic] for the
Llama: a proof under L1–L5 and A, checked in §5.

Batch table N[x, v] = #{p: tok_p = x, y_p = v}, c_x its row sums, N̄ = N − c 1ᵀ/V, T = ‖N̄‖²_F.
Token-aggregated cotangent of stream coordinate i: D_{x,i} = Σ_{p∈x} d_{p,i} = −(N̄ U_{·i})_x / P.

- Every token-determined group's coherent stream step is along D:  m_{p,i} = −η ν κ_g D_{x_p,i}/‖D_i‖, with
  κ_w2 = (11/4)√(c s₂) = 0.4001, κ_w1 = √(c (11/4) E[silu'(a)²]/9) = 0.2468, κ_w3 = √(c (11/4) E[silu(a)²]/3) = 0.2413
  (a ~ N(0, 1/3); s₂ = E[silu²]/3 = 0.03326; `consts.py`). Per block 0.8882; four blocks K_mlp = 3.553.
  They are parallel, so amplitudes add: the coherent part scales like (number of groups)², the incoherent like the number.
- Joint stream change per coordinate: rms(δh)²/η² = ν²[K²/P_s + Σ_g κ_g²(π/2)/n_g] + 1 (embedding) + gains.
  Joint stream fan h_J = (πP_s/2) Σ_g κ_g²(n/n_g)/K² = 3.2 at the demo batch (a single group: 60).
- 1/P_s = E_u[Σ_x c_x D_x²/(P Σ_x D_x²)], D = N̄u, u ~ N(0, I_V): the Gaussian-row token count.
- Logits. δZ = δU h + U δh. With E[UUᵀAUUᵀ] = σ⁴(n²A + nAᵀ + n tr(A) I) for U ∈ R^{V×n} iid N(0, σ²):

      Head_F/P = (ν/n)² n V (1 + c(n−1)/P_h)                  Head_H/P = (ν/n)² n (1 + c(n−1)/P_h^π)
      Stream_F/P = σ0² ν⁴ K² (1/P_s)(1 + (V+1)/n) + incoherent      (≈ V σ_U² ‖δh‖²: the head reads the stream incoherently)
      Stream_H/P = σ0² ν⁴ K² [(1 + 1/n) χ_H + (1−π₂)/(n P_s)] + incoherent
      Cross_M/P = ν³ K σ0 √c X_M                                  (flat in n)
      χ_H = Σ_x c_x N̄_x H N̄_xᵀ/(P T),  X_M = Σ_x c_x (N̄_x/σ)ᵀ M N̄_x/(P √T),  σ_v = ‖N̄_{·v}‖
      n₂^H = (1−π₂)/(P_s χ_H): the joint coherent stream's fan-out fan in the curvature metric.
      aligned gain of the stream groups: Σ η‖G‖₁ = η ν² K σ0 √T/P (flat in n).

- Not derived: the attention groups' amplitudes (wq, wk, wv, wo need the attention kernel A: S_o = A S_v Aᵀ and the
  backward Gram through A) and the readers' non-aligned coherent part (the random back-projection W2 diag(γ²) W2ᵀ − mean,
  relative energy ∝ (n/n_h) Eγ⁴/(Eγ²)², width-flat). Minimal premise: the attention logits' law at init (QK-norm:
  unit-variance logits per pair); then both are quadratures over the declared law.

## 3. The 1.4–3.3× failure, fixed [numerical; `toyfix.py`, the referee's toy, relu features, 6 seeds, K = 64 columns]
log(measured ‖δZ‖² / law), widths 32 / 64 / 128 / 256 / 512:

| V | round 1 (centred, c ρ) | (★) with the mean term |
|---|---|---|
| 16 | +0.211 +0.233 +0.273 +0.258 +0.286 (se 0.013–0.029) | −0.042 −0.048 −0.027 −0.051 −0.030 (se 0.009–0.022) |
| 4096 | +0.345 +0.354 +0.370 +0.376 +0.380 (se 0.002–0.010) | −0.0025 −0.0033 −0.0033 −0.0034 −0.0034 (se 0.0001–0.0002) |

The mean term erf(z_i/√2) carries 84–89% (V = 16) and 99.7–99.9% (V = 4096) of ‖t_head‖². Cross term 2⟨f_W, f_U⟩/‖δZ‖²:
measured +0.076 to +0.079, formula +0.076 to +0.080 (V = 16). Residual −3 to −5% at V = 16: relu columns are not Gaussian.

## 4. Shipped Engine arm, dense Llama [numerical; `joint.py`, `agg.py` → `agg_dense.out`]
`arms.build(plan.config("dense","engine",…))`, float64, real text, V = 50,304, S = 128, B = 4 (P = 512), head dim 16,
widths 64 / 128 / 256, seeds 4 / 4 / 3, 39 groups. JVPs by central differences. Logits = h Uᵀ, so every logit Gram is
an n × n contraction with UᵀMU. Virtual columns K = 12 (8 at 256).

### 4.1 Joint row: log(executed first-order ‖δZ‖² / formula), mean ± se
| read | 64 | 128 | 256 | t only | quadrature of groups |
|---|---|---|---|---|---|
| logits, Frobenius | −0.022 ± 0.011 | −0.028 ± 0.005 | −0.031 ± 0.010 | −0.003 to −0.017 | +1.28 to +1.65 |
| logits, H(unigram) | −0.025 ± 0.014 | −0.029 ± 0.006 | −0.037 ± 0.011 | −0.013 to −0.033 | +1.99 to +2.19 |
| stream z₁ | −0.013 ± 0.007 | −0.032 ± 0.012 | −0.028 ± 0.009 | | +0.77 to +0.85 |
| stream z₃ | −0.019 ± 0.013 | −0.034 ± 0.006 | −0.037 ± 0.009 | | +1.62 to +1.71 |
| stream z₀ (embedding + gain) | −0.014 ± 0.006 | −0.015 ± 0.008 | +0.019 ± 0.027 | +0.43 | +0.00 |

Gain-exact variant (`t2.py`): logits F +0.004 ± 0.011 / −0.014 ± 0.004 / −0.016 ± 0.007; H +0.000 ± 0.015 / −0.014 ± 0.003 /
−0.022 ± 0.008. Only `w2` has a non-Gaussian row gain: E|G|/sd = 0.777–0.782 against 0.798 (SwiGLU product input).
So the law holds within 1–4% in energy. The quadrature of the groups' own rows is low by 3.6–9×: cross-group terms
carry 72–81% (Frobenius) and 86–89% (curvature) of the joint row.

### 4.2 Pairs
- Groups' own ‖f_g‖²: rms log error 0.057–0.089. Worst: `w2` (formula high by 10–25%; non-Gaussian input) and `wo`
  (±0.15, P_eff of a few positions). These are the reads round 1's rule already flags (R9).
- Cross-group terms: the formula misses their sum by −0.022 ± 0.010 / −0.027 ± 0.004 / −0.029 ± 0.006 of the joint (F),
  −0.023 / −0.027 / −0.035 (H).
- Pair cosines among groups above 1e-3 of the largest: mean +0.17 to +0.19 (F), +0.23 to +0.33 (H). Minimum −0.013
  (F), +0.001 (H); 1–5% of pairs negative in F, none in H. The kind × kind table (measured | formula, share of the
  joint) is in `agg_dense.out`; every cell agrees within 0.005 except `w2`×`w2` (0.065 | 0.077) and `w2`×readers
  (0.040 | 0.043).
- Head × stream: 2·cross = −0.1% to +0.4% of the joint in F, +7% to +14% in H.

### 4.3 What the joint row is made of (per position, unit base lr², mean ± se)
| width | F: head own | F: stream groups | H: head | H: stream | H: 2·cross | aligned gain Σ η‖G‖₁ (head part) |
|---|---|---|---|---|---|---|
| 64 | 9.78e7 ± 0.23e7 | 1.935e9 ± 0.057e9 | 1580 ± 24 | 6.06e4 ± 0.23e4 | 4439 ± 400 | 804.8 ± 12 (200.7) |
| 128 | 7.82e7 ± 0.50e7 | 9.47e8 ± 0.82e8 | 1059 ± 29 | 3.94e4 ± 0.52e4 | 4076 ± 360 | 788.0 ± 8 (186.3) |
| 256 | 6.94e7 ± 0.20e7 | 3.52e8 ± 0.21e8 | 793 ± 8 | 2.14e4 ± 0.24e4 | 3529 ± 420 | 768.0 ± 11 (181.1) |

Measured RMS slopes per doubling (seeds paired): logits F −0.50 ± 0.07 (64→128), −0.59 ± 0.06 (128→256); logits H
−0.31 ± 0.11, −0.31 ± 0.05; joint stream change per coordinate rms(δz₃)²/η² = 15,478 / 14,842 / 11,153, i.e.
−0.03 ± 0.05 and −0.17 ± 0.05; aligned gain −0.03 and −0.04 (flat).
Amplitudes along the joint stream step at z₃, width 256 (`kinds_dense_z3.out`): w2 25.8, w1 18.5, w3 18.1, wo 19.9,
wv 14.4, wq 5.0, wk 3.0, embedding 0.7; total 105.5 per unit base lr. The hidden groups move the stream about 100×
more than the embedding does.

### 4.4 Second order (executed joint sign step at base lr 2^k against first order)
| base lr | 64: F / H / gain | 128 | 256 |
|---|---|---|---|
| 2^-12 | 0.995 / 0.994 / 1.004 | 0.994 / 0.991 / 1.000 | 1.005 / 1.004 / 1.000 |
| 2^-10 | 0.948 / 0.944 / 0.998 | 0.944 / 0.931 / 0.985 | 0.991 / 0.985 / 0.989 |
| 2^-8 | 0.607 / 0.593 / 0.832 | 0.608 / 0.571 / 0.809 | 0.733 / 0.709 / 0.838 |
| 2^-6 | 0.150 / 0.135 / 0.338 | 0.151 / 0.127 / 0.358 | 0.224 / 0.191 / 0.395 |

The bilinear head × stream term ‖δU δh‖²/‖δU h‖² is 0.0003–0.0009 at 2^-12, 0.004–0.015 at 2^-10, 0.07–0.19 at 2^-8,
0.7–0.8 at 2^-6. The first-order row is the executed row for base lr ≤ 2^-10 (first warmup steps); at the CPU optimum
(2^-8) without warmup it overstates ‖δZ‖² by 1.4–1.75×.

## 5. Leading-order closed form against the same runs [numerical; `closedform.py` → `closedform.out`]
Batch kernels at P = 512: P_s = 77–82 (se 2.4–5), χ_H = 1.14–1.24e-4. log(measured / closed), 64 / 128 / 256:
- aligned gain of the MLP groups, η ν² K_mlp σ0 √T/P: −0.023 ± 0.017, −0.025 ± 0.006, −0.032 ± 0.003. Holds.
- head's aligned gain, ν √c Σ_v σ_v/P: +0.152 ± 0.004, +0.077 ± 0.007, +0.047 ± 0.007 (L2: tends to 0 with width).
- curvature / Frobenius readout ratio of the joint stream step, (1−π₂) + (n+1) χ_H P_s: −0.002 ± 0.030, −0.041 ± 0.045,
  −0.076 ± 0.10. Holds: the attention groups do not change χ_H measurably.
- alignment: cos(w2, w2') at z₃ = 0.531 / 0.682 / 0.776 (se 0.004–0.014), rising to the closed value 1; cos(w2, reader) =
  0.42 / 0.48 / 0.53; cos(reader, reader) = 0.35 / 0.38 / 0.41 (readers keep a width-flat non-aligned part).
- `w2`'s own stream step (P300 with P_s): −0.10 to −0.24. **Fails** (the SwiGLU product input; round 1's C10/R9).
- head's own row F: −0.20 ± 0.05, −0.20 ± 0.04, −0.11 ± 0.08; in H: −0.24 to −0.41. **Fails in H** (the π-weighted row
  count plus the common shift are not in the closed form); the head is ≤ 3% of the H row.
- joint logits with the MLP groups only: +0.75 / +0.72 / +0.48 (F), +0.81 / +0.75 / +0.51 (H): a lower bound, low by
  1.6–2.2×. Implied K/K_mlp = 1.60 ± 0.06 / 1.56 ± 0.02 / 1.40 ± 0.05: the attention groups and the non-aligned parts.
- Effective number of aligned groups G_eff = joint / Σ own = 3.6–5.6, so the joint stream fan is
  h_J = (πP_s/2)/G_eff ≈ 22–35 at P = 512 (the measured 64→256 stream slope −0.10 ± 0.04 per doubling; h_J = 37 gives −0.12).
  The closed lower value 3.2 assumes all 12 MLP groups parallel.

## 6. Demo shape [closed form on counted demo batches; `demo.py` → `demo_B256.out`, `demo_tables.py` → `demo_tables.out`]
Three real batches of B = 256, S = 1024 (P = 262,144): P_s = 35.9 ± 0.6 (ratio of expectations), 38.9 ± 0.8 (exact,
MC se 1.8); χ_H = (5.73 ± 0.12)e-4; **n₂^H = 48.3 ± 0.4**; X_F = 0.393 ± 0.004; X_H = (1.218 ± 0.016)e-3;
P_h = 46.4 ± 0.2 (all rows), P_h^π = 68.7 ± 0.5; √T/P = 0.01634; Σ_v σ_v/P = 0.3806.
Rows per position per unit base lr², K = K_mlp (derived) to 1.85 K_mlp (CPU bracket), h_J = 3.2 to 17:

| | 256 | 2048 | secant per doubling (RMS) |
|---|---|---|---|
| Frobenius: head own | 5.80e7 | 4.68e7 | |
| Frobenius: stream groups | 3.9e8 – 1.42e9 | 5.0e7 – 1.74e8 | |
| Frobenius: stream share | 0.87 – 0.96 | 0.51 – 0.78 | **−0.37 to −0.46** |
| H(unigram): stream | 4.8e4 – 1.67e5 | 4.1e4 – 1.42e5 | |
| H(unigram): stream share (2·cross, head) | 0.91 – 0.95 (0.04–0.08, 0.005–0.016) | 0.90 – 0.94 | **−0.034 to −0.037**; ‖δZ‖²_H: −0.069 to −0.075 |
| aligned gain: stream groups + head | 137 – 254 + 77.7 | same | 0 |

- Frobenius: the dominant term is the hidden groups' coherent stream step read incoherently by the head (V ≫ n):
  V σ_U² ‖δh‖² ∝ n⁻¹. The head's own row is past its fan (72) and flat; it reaches half the row only near 2048.
- Curvature at the unigram: the dominant term is coherent in the stream and in the readout. Its only width
  dependence is (1 + 1/n) + n₂^H/n with n₂^H = 48, not V_eff^H = 132: the joint coherent stream step points at each
  token's frequent successors.
- One-step quadratic optimum of that row: η* = gain/‖δZ‖²_H = 2^-8.6 → 2^-8.4 (K_mlp), 2^-9.4 → 2^-9.2 (1.85 K_mlp):
  +0.07 octaves per doubling.
- Not at leading order: the attention groups' K and their own χ_H (bracketed, not derived); L2 at 256 (logit sd 0.58).

## 7. Hybrids and the KDA gate [numerical: `agg_kda.out`, `gate.out`, `kda_exec_*.out`; closed forms heuristic]
Demo hybrids are (kda, kda, kda, attention) / (gdn, gdn, gdn, attention): gates at blocks 0–2 only.
- rms(δz_l) is the joint row with identity readout at block l's normed input: (★) with M = I on z_l. Check on the
  KDA Engine arm (P = 512, 2 seeds): log(measured/formula) z₁ +0.021 ± 0.025 / +0.022 ± 0.021, z₂ +0.017 ± 0.040 /
  +0.009 ± 0.022, z₃ +0.058 ± 0.002 / +0.011 ± 0.022 (64 / 128); gate pre-activations a₀ −0.057 ± 0.063 / +0.013 ± 0.091,
  a₁ +0.015 ± 0.030 / +0.025 ± 0.017, a₂ +0.011 ± 0.038 / +0.006 ± 0.024; logits +0.059 / −0.014 … (file).
- Gate: a² = D² + U² + R² + cross. Per gate coordinate, D_inc² = (1/3)(ην/n)² n. Rendered law gives
  ρ_U = 3 m_d σ0² (1 + c(m_d−1)/P_u) = 0.0625(1 + …) at head dim 16 (measured 0.069–0.077), 0.25(1 + 40.1/P_u) at the demo.
  [proved given `f_down` independent of δz_l] R² = (1/3) σ_d² n rms(δz_l)², so **ρ_R(l) = σ0² rms(δz_l)²/η²**.
  Check: log(R² measured / closed) = −0.012 ± 0.093, −0.137 ± 0.188 (64; blocks 1, 2), +0.148 ± 0.101, −0.071 ± 0.028 (128).
  At block 0 R is the gate bias's own step plus the embedding and gain: ρ_R(0) = 2/768 + 3n/ν².
- CPU first-order values: rms(δz_l)²/η² = 2.03 / 15,215 ± 8,000 / 64,855 ± 30,000 (64), 2.09 / 16,739 ± 9,500 /
  63,936 ± 39,000 (128); shares of a²: block 0 D 0.88–0.92; block 1 R 0.88; block 2 R 0.94–0.98.
  n_gate = 111 ± 5 / 2,675 ± 1,110 / 7,004 ± 2,915 (64), 126 ± 12 / 3,547 ± 2,445 / 10,855 ± 6,569 (128).
- **The hybrids' first-order rows are not executed rows.** KDA, width 64, seed 1: 70% of the first-order ‖δz₃‖² sits at
  sequence positions < 4 (the delta mixer's output norm where o ≈ 0); the executed step equals first order only for
  base lr ≤ 2^-22, is 1.18× at 2^-18, 0.45× at 2^-14, 0.25× at 2^-12, 0.07× at 2^-8. It is seed-dependent (heavy-tailed):
  width 128, seed 1 has 19% at positions < 4 and 0.93× at 2^-12, 0.29× at 2^-8; two-seed means at 2^-12: 0.25 (64), 0.58 (128).
  Dense: 0.99 at 2^-12.
- Demo shape. Derivable: the MLP groups' aligned part, rms(δz_l)²/η² ≥ 2 + (ν · 0.888 · l)²/P_s = 2 / 1,444 / 5,770 /
  12,980 for l = 0..3, so ρ_R(l) ≥ 0.003 / 1.88 / 7.5 / 16.9. With P_d ∈ [38.9, 129.3] (P_u = P_d):
  n_gate(0) = 92–270; n_gate(1) ≥ 207–652; n_gate(2) ≥ 551–1,796; (block 3 is attention; a gate there would have
  ≥ 1,125–3,702). Not derived: the delta mixers' own aligned amplitude (CPU first order: 10–26× the MLP-only value at
  l = 1, 2, and not an executed quantity) and P_d at the demo batch.

## 8. Failed, open, minimal premises
- Failed: round 1's centred joint law (§3); quadrature of groups (§4.1); closed `w2` own step and head-in-H (§5); "all
  token-determined groups parallel, h_J = 3" (G_eff is 4–5, not 12–28); "V_eff^H = 132 sets the curvature fan-out fan"
  (48 for the joint coherent step).
- Open: (i) the attention kernel's quadrature (K of wq, wk, wv, wo; their head-count dependence at fixed head dim: wo
  and wv amplitudes fall 25% from 128 to 256 against 7% for the MLP groups); (ii) the readers' non-aligned part;
  (iii) the hybrids at usable lr (a first-order law is the wrong object; needs the output-norm singularity's law);
  (iv) exact (not ratio-of-expectations) χ_H; (v) past step 1: every kernel here is an init kernel.

## 9. GDN hybrid [numerical; `agg_gdn.out`, 1 seed per width]
(★): logits +0.002 (64), −0.072 (128) in F; +0.000, −0.070 in H; z₁..z₃ −0.024 to +0.002 (64), −0.013 to −0.072 (128).
rms(δz_l)²/η² (first order) = 2.09 / 7,165 / 39,670 / 80,113 (64), 2.06 / 10,277 / 127,940 / 494,730 (128).
Executed / first-order ‖δZ‖² at base lr 2^-12: 0.61 (64), 0.12 (128). Its first-order width slope (+0.76 per doubling,
one seed) is the output-norm singularity, not a scaling law.

## Files
`joint.py` (main: kernels, executed step, formula), `agg.py`, `closedform.py`, `consts.py`, `demo.py`, `demo_tables.py`,
`gate.py`, `kinds.py`, `t2.py`, `kda_exec.py`, `toyfix.py` (+ `reftoy.py`, the referee's toy), `diag_w2.py`,
`wishart_mc.py`, `dumpgroups.py`; logs `*.out`; raw Grams `{dense,kda,gdn}_w*_s*.npz` (FF, TT, CORR per metric).
