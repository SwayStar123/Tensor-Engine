# R4 hand-back: O7, joint rows

Work dir: `<scratch>/work2/R4`. Full write-up: `DETAILS.md` there (written). Nothing fitted. c = 2/π, ν = 256, σ0² = 1/768, η = base lr.

## 0. Result
- The dense Llama's joint logits row is given by a kernel formula that holds on the shipped Engine arm within 1–4% in energy, in both metrics. A closed form exists only at leading order and only for the MLP groups and head; the attention groups' amplitude is not derived.
- The joint row is not the quadrature of the groups' rows: cross-group terms carry 72–89% of it.
- Demo shape, first order, init kernels: Frobenius slope −0.37 to −0.46 per doubling (256→2048); curvature at the unigram −0.034 to −0.037 (‖δZ‖²_H: −0.07).
- The hybrids' first-order rows are not executed rows at any usable lr.

## 1. Theory
Setup: f_g = 𝒥_g[sign G_g]; δZ⁽¹⁾ = −Σ η_g f_g. Matrix group: ψ_ij = 𝒥_i ξ_j (ξ_j the input's column over the P uses), d_i = 𝒥_iᵀe.

- **J0 [proved, exact].** ‖δZ⁽¹⁾‖²_M = Σ η_g η_g' ⟨f_g, f_g'⟩_M. Dropped: second order, which contains the bilinear δU·δh exactly.
- **J1 [proved].** Gaussian entries: E sign G = erf(z/√2); centred pair: E[u u'] = c·asin ρ. Round 1's law used c·ρ and no mean.
- **J2 [proved].** Premise A: given 𝔉 (all backward Jacobians), each family's columns are iid N(μ, S), families independent. A family = groups reading one input (wq/wk/wv; w1/w3; others alone). Then
  - m_g = n Σ_i 𝒥_i a_i, a_i = μ erf(z_i/√2) + √c e^{−z_i²/2} S d̂_i
  - E⟨f_g, f_g'⟩ = ⟨m_g, m_g'⟩ exactly across families
  - same family: (1−1/n)⟨m_g, m_g'⟩ + n Σ_ii' tr(𝒥_iᵀM𝒥_i' Ξ_ii'), Ξ round 1's two-row kernel (asin ρ plus a rank-2 term)
  - **E‖δZ⁽¹⁾‖² = ‖Σ η_g m_g‖² + Σ_fam v_fam**, v_fam = n Σ η_iη_i' [tr(𝒥ᵀM𝒥'Ξ) − aᵀ𝒥ᵀM𝒥'a'] ≥ 0.
- **Kernels that suffice [proved by the formula]:** per family μ, S; per group the cotangent rows d_i; per pair the backward cross Gram 𝒥^g_iᵀM𝒥^g'_i', contracted with a aᵀ (every pair) and with Ξ (inside a family only).
- **Vanishing.** Fluctuation cross terms between families vanish in expectation only [proved under A]. Mean cross terms never vanish exactly: ⟨m_g, e⟩ = −E‖G_g‖₁ < 0, so the e-part of ⟨m_g, m_g'⟩_F is positive; the orthogonal part has no sign constraint (counterexample in DETAILS). Groups sharing the stream index are not private families: product-of-means there is [heuristic], O(1/P_eff).
- **Centred inputs [proved]:** every matrix input of the dense Llama at init has μ = 0 (sign-flip symmetries of the init). The mean term matters for relu/sigmoid-gated inputs.
- **Estimator used in all checks:** t_g = 𝒥_g[Û], Û_ij = erf(z_i/√2) + √c e^{−z_i²/2}(G_ij − ḡ_i)/σ_i (row mean/sd along the fan-in); correction 𝒱 − 𝒱̂ from virtual Gaussian columns (directions sign(Gw)wᵀ against û(Gw)wᵀ). (★) ‖Ση f‖² = ‖Ση t‖² + Σ_fam(𝒱 − 𝒱̂).

## 2. The 1.4–3.3× failure, fixed [numerical; `toyfix.py`, referee's relu toy, 6 seeds]
log(measured / law), widths 32–512:

| V | round 1 | (★) |
|---|---|---|
| 16 | +0.21 to +0.29 (se 0.013–0.029) | −0.027 to −0.051 (se 0.009–0.022) |
| 4096 | +0.345 to +0.380 | −0.0025 to −0.0034 (se 0.0002) |

The mean term carries 84–99.9% of the head's tangent. Residual at V = 16: relu columns are not Gaussian.

## 3. Shipped Engine arm, dense [numerical; `joint.py`, `agg_dense.out`]
`arms.build`, float64, real text, V = 50,304, S = 128, B = 4, head dim 16, widths 64/128/256, seeds 4/4/3, 39 groups. log(executed first-order ‖δZ‖² / (★)):

| read | 64 | 128 | 256 | quadrature of groups |
|---|---|---|---|---|
| logits F | −0.022 ± 0.011 | −0.028 ± 0.005 | −0.031 ± 0.010 | +1.28 to +1.65 |
| logits H(unigram) | −0.025 ± 0.014 | −0.029 ± 0.006 | −0.037 ± 0.011 | +1.99 to +2.19 |
| stream z₃ | −0.019 ± 0.013 | −0.034 ± 0.006 | −0.037 ± 0.009 | +1.62 to +1.71 |

- A 3% bias remains. A gain-exact variant (√c replaced by each row's E|G|/sd, [heuristic]) gives F +0.004 ± 0.011 / −0.014 ± 0.004 / −0.016 ± 0.007. Only `w2` rows are non-Gaussian (0.78 against 0.798).
- Groups' own rows: rms log error 0.06–0.09; worst `w2` (formula 10–25% high) and `wo` (±0.15).
- Cross terms: missed by −0.02 to −0.035 of the joint. Pair cosines: mean +0.17 to +0.19 (F), +0.23 to +0.33 (H); 1–5% of pairs slightly negative in F (min −0.013), none in H.
- Head × stream: 2·cross = −0.1% to +0.4% of the row (F), +7% to +14% (H).
- Row composition per position per η²: F head 9.8e7 / 7.8e7 / 6.9e7, stream groups 1.94e9 / 9.5e8 / 3.5e8; H head 1580 / 1059 / 793, stream 6.1e4 / 3.9e4 / 2.1e4.
- Measured RMS slopes per doubling at this shape: F −0.50 ± 0.07, −0.59 ± 0.06; H −0.31 ± 0.11, −0.31 ± 0.05; aligned gain Σ η‖G‖₁ = 805 / 788 / 768 (flat).
- Hidden groups move the stream about 100× more than the embedding: rms(δz₃)²/η² = 15,478 / 14,842 / 11,153.
- **Second order.** Executed / first-order ‖δZ‖² (F): 0.995 at 2^-12, 0.94–0.99 at 2^-10, 0.61–0.73 at 2^-8, 0.15–0.22 at 2^-6. Bilinear ‖δUδh‖²/‖δUh‖²: 0.004–0.015 at 2^-10, 0.07–0.19 at 2^-8. First order is the executed row only for η ≤ 2^-10.

## 4. Leading-order closed form [heuristic: proof under zero branch share, uniform softmax, Gaussian head, orthogonal tokens, ratio of expectations]
N[x,v] the batch's (token, next token) counts, N̄ = N − c 1ᵀ/V, T = ‖N̄‖²_F.
- Every token-determined group's coherent stream step is along the token-aggregated cotangent, amplitude η ν κ_g: κ_w2 = 0.4001, κ_w1 = 0.2468, κ_w3 = 0.2413 (quadrature, `consts.py`); four blocks K_mlp = 3.553. Parallel groups add in amplitude.
- Head_F/P = (ν/n)² n V (1 + c(n−1)/P_h); Stream_F/P = σ0²ν⁴K²(1 + (V+1)/n)/P_s; Stream_H/P = σ0²ν⁴K²[(1+1/n)χ_H + (1−π₂)/(nP_s)]; Cross_M/P = ν³Kσ0√c X_M; stream aligned gain = ην²Kσ0√T/P. χ_H, X_M, P_s are sums over N (DETAILS §2).
- Checks at CPU shape (`closedform.out`), log(measured/closed), 64/128/256:
  - MLP aligned gain: −0.023 ± 0.017, −0.025 ± 0.006, −0.032 ± 0.003. Holds.
  - Curvature/Frobenius readout ratio (1−π₂) + (n+1)χ_H P_s: −0.002 ± 0.03, −0.04 ± 0.05, −0.08 ± 0.10. Holds.
  - cos(w2, w2') = 0.53 / 0.68 / 0.78, rising to the closed value 1; readers saturate lower (0.35–0.53).
  - **Fails:** `w2` own step −0.10 to −0.24; head row in H −0.24 to −0.41 (≤ 3% of the row).
  - MLP-only joint row is low by 1.6–2.2×: implied K/K_mlp = 1.60 / 1.56 / 1.40.
- Joint stream fan: h_J = (πP_s/2)/G_eff, G_eff = 3.6–5.6 measured (not 12).

## 5. Demo shape [closed form on three counted batches, B = 256, S = 1024; `demo_B256.out`, `demo_tables.out`]
P_s = 35.9 ± 0.6 (exact 38.9 ± 0.8); χ_H = (5.73 ± 0.12)e-4; **n₂^H = (1−π₂)/(P_sχ_H) = 48.3 ± 0.4**; P_h = 46.4, P_h^π = 68.7. K from K_mlp (derived) to 1.85 K_mlp (CPU bracket, [numerical]):

| | 256 | 2048 | secant per doubling (RMS) |
|---|---|---|---|
| F: stream share | 0.87–0.96 | 0.51–0.78 | −0.37 to −0.46 |
| H: stream share | 0.91–0.95 | 0.90–0.94 | −0.034 to −0.037 |

- Frobenius: dominant term is the hidden groups' coherent stream step read incoherently by the head (V ≫ n), ∝ n⁻¹. The head's own row is flat and reaches half only near 2048.
- Curvature at the unigram: dominant term is coherent in stream and readout; width dependence is 1 + 1/n + n₂^H/n. The fan is 48, not V_eff^H = 132.

## 6. Tie-in for R1 (statistics a functional would read; first order, init kernels)
- Aligned gain per η, flat in width: stream groups 137 (K_mlp) to 254, head 77.7.
- Curvature second moment ‖δZ‖²_H per position per η²: 5.3e4 → 4.6e4 (K_mlp), 1.75e5 → 1.50e5 (1.85 K_mlp) over 256→2048; slope −0.069 to −0.075 per doubling.
- One-step quadratic optimum gain/‖δZ‖²_H: 2^-8.6 → 2^-8.4 (K_mlp), 2^-9.4 → 2^-9.2: +0.07 octaves per doubling, just under τ = 0.083.
- At the true init softmax the curvature is Frobenius/V to leading order, where the same ratio drifts +0.7 to +0.9 per doubling.
- Caveats: init kernels only; valid for η ≤ 2^-10.

## 7. Hybrids and the KDA gate [`agg_kda.out`, `gate.out`, `kda_exec_*.out`, `agg_gdn.out`]
Demo hybrids are three delta blocks then attention: gates exist at blocks 0–2 only.
- rms(δz_l) is (★) with identity readout at z_l. KDA arm (P = 512, 2 seeds, widths 64/128): z₁..z₃ +0.009 to +0.058 (se 0.002–0.04); gate pre-activations a₁, a₂ +0.006 to +0.025 (se 0.02–0.04), a₀ −0.06 ± 0.06 / +0.01 ± 0.09. GDN (1 seed): logits +0.002 (64), −0.07 (128).
- Gate: **ρ_R(l) = σ0² rms(δz_l)²/η²** [proved given `f_down` independent of δz_l]; check log(R² measured/closed) −0.01 ± 0.09, −0.14 ± 0.19, +0.15 ± 0.10, −0.07 ± 0.03. ρ_U = 3 m_d σ0²(1 + c(m_d−1)/P_u): 0.0625(1+…) at head dim 16 (measured 0.069–0.077), 0.25(1 + 40.1/P_u) at the demo. At block 0, ρ_R = 2/768 + 3n/ν² (the gate bias's own step).
- CPU first-order values: rms(δz_l)²/η² ≈ 2 / 15,000–17,000 / 64,000 (se about 50%); R is 0.88 of a² at block 1 and 0.94–0.98 at block 2; n_gate = 111–126 / 2,700–3,500 / 7,000–10,900 (se 40–60%).
- **These are not executed quantities.** KDA width 64 seed 1: 70% of first-order ‖δz₃‖² sits at sequence positions < 4 (the delta mixer's output norm where o ≈ 0). Executed/first-order: 1.18 at 2^-18, 0.45 at 2^-14, 0.25 at 2^-12. Seed-dependent: 0.93 at 2^-12 for width 128 seed 1. GDN: 0.61 (64), 0.12 (128) at 2^-12.
- Demo shape, derivable part only (MLP aligned): rms(δz_l)²/η² ≥ 2 / 1,444 / 5,770 for l = 0, 1, 2, so ρ_R ≥ 0.003 / 1.88 / 7.5. With P_d ∈ [38.9, 129.3]: **n_gate(0) = 92–270; n_gate(1) ≥ 207–652; n_gate(2) ≥ 551–1,796.** Block 3 has no gate (a gate there would have ≥ 1,125–3,702). The delta mixers' own amplitude and P_d at the demo batch are undetermined.

## 8. Failed
- Round 1's centred joint law; quadrature of groups.
- Closed `w2` own step; closed head row in H.
- "All token-determined groups parallel": G_eff is 4–5.
- "V_eff^H = 132 is the joint row's curvature fan": it is 48.
- First-order rows for the hybrids.

## 9. Open, with minimal premises
- Attention groups' K and their own χ_H: need the attention logits' law at init (QK-norm: unit variance per pair); then a quadrature. Their amplitude falls with head count at fixed head dim (wo, wv −25% from 128 to 256 against −7% for MLP groups): not derived.
- Readers' non-aligned coherent part (random back-projection through `w2`).
- Hybrids at usable lr: needs the law of the output-norm singularity; P_d at the demo batch.
- Exact (not ratio-of-expectations) χ_H; uniform-softmax premise at width 256 (logit sd 0.58).
- Everything past step 1.

`NEEDS.md` asked NUM2 for nothing blocking. Scripts, `.out` logs and raw Gram files (`{dense,kda,gdn}_w*_s*.npz`) are in the work dir; start with `DETAILS.md`, `agg_dense.out`, `demo_tables.out`.