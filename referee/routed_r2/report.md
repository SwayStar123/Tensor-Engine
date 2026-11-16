# Routed-r2 referee: the routed product's cross-member correlation ρ (P106, P107, P117)

Inputs: `origin/pro-answers` `pro_prompts/P106_routed_c_reduction.md`, `P107_routed_frozen_many_member_rate.md`,
`P117_routed_moe_product_correlation_complete.md`, and `pro_answers/p106.txt`, `p107.txt`, `p117.txt`. Givens:
`pro_answers/verify/p78.md`.

Scripts are in `referee/routed_r2/` on this branch, with raw logs in `logs/`:
- `simb.py` is the p78 exact model (`sim.py`), batched over seeds. It adds per-group step multipliers (μP),
  normalised routing, Adam's first step g/(|g| + ε) and φ = id. `check_simb.py` shows that it equals `sim.py` seed by
  seed (relative difference ≤ 4·10⁻¹⁶, raw / frozen / rms / norm streams).
- `c30.py` is the p78 Monte Carlo of eq. (30) at finite F.
- `c1.py` is an independent Monte Carlo of the F → ∞ coefficient c₁. It uses Gaussian macro outputs and fresh local
  rows, i.e. P106 (3.3)–(3.7) = P117 (44)–(48).
- `theory_p117.py` (Theorem 4A/4B, (55)) and `theory_p107.py` ((8.7), (9.1)–(9.2)) are quadrature and Monte Carlo
  of the answers' closed forms.
- `runs.py`, `check_c1.py`, `check_c30.py` are the jobs.

ρ is always a ratio of expectations pooled over seeds; ± is one delta-method standard error. η → 0 is taken exactly by
jvp. Every numerical check below compares a simulation of the model against an answer's formula and could fail. None
failed outright; two claims hold only far out in k (marked).

## Headline

1. **P106 is right that c can be negative, and it happens at ordinary sizes.** P106 proved c₁ < 0 only at
   N = 2^3000, with |c₁| ≥ 2⁻³⁰¹/(N−1). At A = V = P = 2, κ = 1, c₁ < 0 already at k = 2:
   - (k−1)c₁ = −0.0023 ± 0.0007 / −0.0044 / −0.0070 / −0.0080 / −0.0096 / −0.0096 / −0.0105 ± 0.002 at
     k = 2 / 4 / 8 / 16 / 32 / 64 / 128, by `c1.py`;
   - the finite-F eq. (30) agrees: c(F = 64) = −0.062 ± 0.004 at k = 8 and −0.108 ± 0.016 at k = 2, by `c30.py`.

   The mechanism is P106's: among correctly classified tokens, the selection favours the one whose summed member
   outputs partly cancel. **"c ≥ 0" and "c comes from a positive Hessian bias" must leave the statement.**
2. **P117's joint-width theorem holds, and it changes the engine statement.** At P = 1 with a frozen stream and
   F/D → γ, ρ → K/(K+J)·T_V, a nonzero constant in D.
   - Under μP rates (B at 1/F, G, U and router at 1/D) the direct B update adds a common −bA·sign(g) to every expert.
     So ρ = Θ(1) even when F is fixed and D → ∞.
   - c/D (ρ → 0 like 1/D) is the equal-step, fixed-F result only.
   - Simulation at V = 8, F = D gives ρ = 0.032 / 0.035 / 0.036 / 0.032 / 0.033 (± 0.003–0.004) at
     D = 16 / 32 / 64 / 128 / 256, against the prediction 0.0345.
   - At F = D the μP and equal-step values are bit-identical, as P117 Theorem 2 says.
   - The open PR #276 text ("ρ = c/D … from the loss Hessian alone") is therefore wrong for the engine's own μP rates.
3. **The p78 F = D sequence was flat within its noise.** With 20 000 seeds (12 000 / 6 000 at D = 256 / 512), equal
   steps give ρ = 0.043 / 0.039 / 0.031 / 0.031 / 0.030 / 0.029 / 0.030 at D = 8 … 512. ρ converges near 0.030
   (P = 4, V = 4, trained stream). It is not c/D, and it does not keep falling.
4. **P107's frozen-stream rate holds.** ρ₀ = C/k + o(1/k), so the count tends to 1 + C, bounded. In the φ = id example,
   (k−1)ρ = 0.0017 / 0.0049 / 0.0058 ± 0.0023 at k = 16 / 64 / 256, against (8.7)'s C = 0.00593.
5. **Two P117 claims are only asymptotic, and the asymptote sits far out:**
   - (77): normalised routing with fixed-ε Adam gives ρ → 0, but only once kε ≫ 1;
   - (65): the trained-stream ρ_∞ > 0 limit is still drifting at k = 128.

## P106 (c's reduction)

| claim | label | verdict | evidence |
|---|---|---|---|
| Missing parameter A (label classes) | — | CORRECT | `c30.py` uses A = V. All checks below use A = V. |
| (1.1) \|silu'\| ≤ 5/4, 0 < φ' ≤ ½ | proved | CORRECT | Grid max of silu' is 1.0998 (p78). |
| (1.2)–(1.7) token grouping; d_ev (1.4); row update (1.5); bounds (1.6); β depends on U only through U² (1.7) | proved | CORRECT | Re-derived from the prompt's definitions. |
| (1.10) c_F = F B_F/((k−1)A_F), exact | proved | CORRECT | Row exchangeability; ⟨M_eh, M_fh'⟩ = ⟨G, G'⟩/F. |
| Thm 1: c = 0 with the member term omitted | proved | CORRECT | U_e ↦ −U_e flips d_e and leaves β_e unchanged. p78: 0.003 ± 0.004. |
| (3.1)–(3.2) ν ∈ [¼, ½] | proved | CORRECT | ν = 0.35578 (quadrature). |
| Thm 2: c₁ = B₀/((k−1)A₀), (3.3)–(3.7) | proved | CORRECT | `c1.py`: 0.02230 ± 0.00046 (V = P = 4, k = 2, κ = ½) against the quoted 0.02302 ± 0.00013. `c30.py` c/F = 0.0220 / 0.0225 / 0.0230 at F = 16 / 64 / 256. |
| (3.8)–(3.13) Gaussian regression; Laplace forms | proved | CORRECT | (3.11) re-derived; the exponent matches via C(I+2ΣC)⁻¹ = (I+2CΣ)⁻¹C. (3.13): ∫∫(st)^{-½}e^{-sx-ty} = π/√(xy). |
| Dimension "V + O(P) not established" | — | GAP (declared) | Honest. The formula is j(N+d) + local 2j + min(d, j). |
| Thm 3: \|c_F − F c₁\| ≤ R, O(1) remainder | proved | CORRECT (structure); constants UNVERIFIED | Covariance comparison plus the tagged-row shift: the first order vanishes by sign(U) symmetry and (1.7). Structure re-derived. c_F − 0.0230F = −0.019 / −0.024 / −0.016 / −0.03 ± 0.02 / −0.01 ± 0.13 at F = 1 / 4 / 16 / 64 / 256 (`c30.py`): O(1). R is astronomically loose (a_* ∝ V^{1−P}(γe^{−½})^N), so it is useless as a certificate. |
| Thm 4: −ρ_r/(k−1) ≤ c₁ ≤ ρ_r < 1 | proved | CORRECT | Bessel bound on the degree-0 map, then count ∈ [0, k]. All measured c₁ lie inside. |
| One occupied token with A = 2 ⇒ c = 0 | proved | CORRECT | Scalar residual sign cancels; U-reflection. p78: P = 1, V = 2 gives 0.002 ± 0.003. |
| Thm 5: c₁ < 0 at A = V = P = 2, κ = 1, N = 2^3000 | proved | CORRECT (conclusion); (6.12)–(6.19) constants UNVERIFIED | The quadrant argument (mixed and both-positive quadrants are 0 by tokenwise flips; the both-negative quadrant selects the smaller \|L\|; g decreasing) is re-derived. The sign holds at every k tested: (k−1)c₁ → about −0.010 (headline 1). The bound 2⁻³⁰¹ understates it by ~90 orders of magnitude. |
| "c ≥ 0 refuted" | proved | CORRECT | Above. |
| "V = 2 ⇒ c = 0 refuted" | proved | CORRECT | c₁(A = V = 2, P = 4, k = 2) = 0.00202 ± 0.00037 (`c1.py`) against the quoted 0.00156 ± 0.00011. |
| (7.1)–(7.2) certificate from a c₁ enclosure | proved | CORRECT (logic) | Not usable with Thm 3's R. |

No WRONG items. **GAP:** the counterexample's size makes negativity look like a curiosity. In fact c₁ < 0 at k = 2.
**Corrected statement:** c₁ ∈ [−ρ_r/(k−1), ρ_r] with either sign. It is positive at V = 4, 8 and negative at
A = V = P = 2, κ = 1 for all k ∈ [2, 128] (numerical).

## P107 (frozen-stream many-member rate)

| claim | label | verdict | evidence |
|---|---|---|---|
| H_pe = a_pe b_pe; reflection H(−B) = −H(B) at fixed d; scale invariance in d | proved | CORRECT | Chain rule. W's update does not enter. |
| §3 saturated-gradient limit, exponential-polynomial sign lemma (3.3) | proved | CORRECT | Elementary. The point that argmax − e_c loses correct-token signs is right. (67) in P117 is the same identity. |
| §5 Gaussian expansion (5.1)–(5.4), (5.6) Hermite bound, (5.7) | proved | CORRECT | Re-derived: oddness in β and in γ kills degrees 0, 1, 3 and the pure quadratics; the remainder is ‖D⁴p‖₁/4! ≤ √24/24. The marks may depend on z arbitrarily, so finite-k marks are covered. |
| (4.7)–(4.8): A_k = k𝒟 + o(k), B_k = k𝒥 + o(k), ρ₀ = C/k + o(1/k) | proved | CORRECT (§6 convergence sketched) | Numerical below. Pointwise convergence of the finite-k C_e(z) to H_∞ is asserted ray by ray; dominated convergence closes it. |
| §6.1 S ≻ 0, Σ ≻ 0, r = DT | proved | UNVERIFIED (plausible) | The exponential-peeling argument was not checked line by line. |
| (6.5), (6.8) explicit concentration / domination bounds | proved | UNVERIFIED | Only domination rests on them. |
| (7.1)–(7.3) angular formula, −1 ≤ C ≤ r − 1, C = 0 at r = 1 | proved | CORRECT | Re-derived; sharpness examples correct. |
| (8.1) P = 1, V = 2 ⇒ ρ₀ ≡ 0 | proved | CORRECT | Sim (φ = √softplus, D = F = 2): 0.0004 ± 0.0009 at k = 64. |
| (8.3) P = 1, V = 3 ⇒ C = 0 | proved | CORRECT | Two halfspaces; E[ZZᵀ1{uᵀZ > 0}] = Σ/2. Sim: (k−1)ρ = −0.006 ± 0.020 / 0.019 ± 0.026 / −0.011 ± 0.023 at k = 8 / 32 / 128. |
| (8.4) mark at P = F = 1, φ = id | proved | CORRECT | Re-derived term by term (router, B, G, U). |
| (8.5)–(8.7) closed C | proved | CORRECT | At x = (1, ½), V = 4, κ = ½: C = 0.00593 (MC of (8.5) + (9.2)). Sim (`p107_id`, 200 000 seeds): (k−1)ρ = 0.0017 / 0.0049 / 0.0058 ± 0.0023 at k = 16 / 64 / 256. |
| ζ_{D,m} > 0 for m ≥ 3; ζ_{D,1} = ζ_{D,2} = 0 | proved | CORRECT | MC: ζ_{2,2} = −0.0003 ± 0.0002, ζ_{2,5} = 0.1159. |
| (9.1)–(9.2) ζ_{2,3} = 3(√3 − √2)/π + 9 arctan√2/π − 3 = 0.0402927 | proved | CORRECT | (9.1) quadrature 0.0402927; MC 0.04022 ± 0.00016. D = 3, 5: 0.06295 / 0.08715 against MC 0.06300 / 0.08675. |
| (9.4)–(9.6) bounds | proved | CORRECT | 0.0345 < ζ_{2,3} < 0.0563; C = 0.0059 < (2/π)ζ = 0.0257. |
| §10 near-tie strips contribute O(k^{−3/2}) | proved | CORRECT | Strip bound (10.1) re-derived. |
| §11 reading of the supplied numbers | numerical | CORRECT | Measurements give \|C\| ≲ 0.1; they do not resolve it. Here (√softplus, D = 2, V = 4, P = 1, F = 2): (k−1)ρ = 0.000 ± 0.026 / 0.020 ± 0.033 / −0.004 ± 0.052. |
| Counterexample to universal o(1/k) uses φ = id | — | GAP (scope) | The P107 prompt left φ unstated, so this is fair. C for the executed φ = √softplus, and at P > 1, is not evaluated. |

No WRONG items. **GAP repair (statement):** with a frozen stream the count tends to 1 + C, C = 𝒥/𝒟 ∈ [−1, DT − 1]
(P107 (4.6)). This is the √k regime with a bounded, possibly nonzero, enhancement. It is not "count = 1".

## P117 (full goal)

| claim | label | verdict | evidence |
|---|---|---|---|
| Thm 1: count ∈ [0, k]; = k iff products equal | proved | CORRECT | Σ_{e<f}‖a_e − a_f‖² identity. |
| (4)–(5) count is one input; X is second order | proved | CORRECT | Algebra. |
| Thm 2: Gram law (10); readout multiplier irrelevant; frozen F = D μP ≡ equal steps; (11) | proved | CORRECT | Linearity of jvp in the direction. Sim: equal and μP give bit-identical ρ at F = D, frozen (`p1_V8` log). |
| (12) loss-visible rank min(V − 1, D) | proved | CORRECT | Softmax sees only centred logits. (p78's RB estimator conditioned on WB, which is finer; still valid.) |
| Thm 3 (15)–(16): exact elimination of B's invisible part | proved | CORRECT | Re-derived: δ, g = 𝒲ᵀδ and Bᵀg depend on B only through 𝒲B. |
| Thm 4A (23): P = 1, frozen, F/D → γ, fixed V: ρ → K/(K+J)·T_V | proved | CORRECT | (25)–(30) re-derived. V = 8, γ = 1: predicted 0.0345 (T_8 = 0.0773 ± 0.0005); sim 0.0317 ± 0.0039 / 0.0352 ± 0.0031 / 0.0363 ± 0.0026 / 0.0321 ± 0.0040 / 0.0329 ± 0.0043 at D = 16 / 32 / 64 / 128 / 256. γ = ¼: predicted 0.0214 (μP), 0.0092 (equal); sim 0.0189 ± 0.0022 / 0.0223 ± 0.0026 (μP) and 0.0086 ± 0.0014 / 0.0099 ± 0.0013 (equal) at D = 32 / 128: μP and equal steps separate as predicted. V = 2: T₂ = 0 predicted; sim −0.005 ± 0.006, 0.009 ± 0.004 (D = 16, 64). |
| (24) T₂ = 0 | proved | CORRECT | As above, and (68). |
| (31) bivariate-normal sign product | proved | UNVERIFIED | Not used by the checks. |
| Thm 4B (33): V → ∞ at any rate; no ν = 1 transition | proved | CORRECT | V = 2D (ν = 2): predicted 0.0968 (T_∞ = 0.2170). Sim 0.074 ± 0.006 / 0.092 ± 0.004 / 0.094 ± 0.003 at D = 16 / 64 / 128, approaching from below (finite-V T_V < T_∞). |
| (41)–(42) μP vs equal K | proved | CORRECT | Algebra (b = 1 vs b = γ). |
| Thm 5: c(F) = F c_∞ + o(F), (48) | proved | CORRECT | Same as P106 Thm 2, with a weaker remainder. |
| (52)–(54) low-rank Laplace forms | proved | UNVERIFIED | Not implemented. |
| (55) P = 1: c/F → μ²L₁²/L₂·T_V | proved | CORRECT | V = 4: predicted 0.01032 ± 0.0002, `c1.py` 0.00961 ± 0.00063. V = 8: predicted 0.02624, `c1.py` 0.0271 ± 0.0009, `c30.py` F = 64: 0.02638 ± 0.00035. |
| Nulls: residual independent of M; P = 1, V = 2; P = F = 1 | proved | CORRECT | Reflections; p78 (39). |
| "c ≥ 0 not proved"; Stein insufficiency example | — | CORRECT | P106 and headline 1 settle it: c can be < 0. |
| Thm 6A (59) closed conditional mean | proved | UNVERIFIED (structure CORRECT) | Parity split RT + SV_loc re-derived. 𝒜, ℬ constants not checked. |
| Thm 6B (64)–(65): trained, P = 1, ρ → ρ_∞ ∈ (0, 1) | proved | CORRECT (numerically consistent, limit not reached) | D = 2, V = 4, F = 2: ρ = 0.052 ± 0.003 / 0.043 ± 0.0015 / 0.034 ± 0.0009 at k = 8 / 32 / 128. Positive, but still falling (p78's P = 4 run: 0.029 at k = 512). |
| (66) frozen ⇒ ρ₀ → 0 | proved | CORRECT | Frozen sim ≈ 0 (P107 table). P107 supplies the rate. |
| (68) P = 1, frozen, V = 2 or D = 1 ⇒ ρ₀ = 0 | proved | CORRECT | Sim: V = 2: 0.0005 ± 0.011, 0.0004 ± 0.0009. D = 1: −0.0018 ± 0.0135, −0.0017 ± 0.0015. |
| (69) normalised, D = P = 1, V = 2, N = k = 2: −1 < ρ₀ < 0 | proved | CORRECT | Sim: −0.450 ± 0.017 (sign), −0.447 ± 0.019 (Adam, ε = 10⁻³). |
| (70)–(72) normalised routing, trained, sign: 0 < ρ_∞ < 1 | proved | CORRECT (numerically) | 0.023 ± 0.001 / 0.019 ± 0.0006 at k = 32 / 128. At k = 8 it is −0.008 ± 0.002, a finite-k sign flip. |
| (73) RMS-ε: xᵀẋ = ε a⁴ eᵀė | proved | CORRECT | Re-derived. |
| (74)–(75) Adam scale identity; sign limit | proved | CORRECT | Elementary. |
| (76)–(77) normalised routing, fixed-ε Adam, trained: ρ → 0 | proved | CORRECT, but **the asymptote needs kε ≫ 1** | ε = 0.1: ρ = 0.0067 ± 0.0013 / 0.0064 ± 0.0011 at k = 32 / 128, no decay. ε = 1: 0.0059 ± 0.0021 / 0.0045 ± 0.0008 / 0.00065 ± 0.00013 at k = 32 / 128 / 512. (78) is the right control variable. |
| §9.1 (79)–(80): under μP a trained embedding gives a √D router tangent | proved | CORRECT (trend) | Mean squared gate tangent, μP, P = 4, trained: 1.56 / 1.76 / 2.13 / 2.78 / 3.93 / 6.04 at D = 16 … 512; frozen P = 1: 0.12 flat. P = 1, 64 seeds: trained 0.45 / 0.62 / 0.98 / 2.09 at D = 16 / 64 / 256 / 512 (∝ D from 256 to 512); frozen 0.12 flat. |
| §9.2 (81) first η correction; no parity forcing ρ₁ = 0 | proved | CORRECT (algebra); (82)–(83) constants UNVERIFIED | p78's ρ₁ = 0 needed the fair-label symmetry of its example. |
| (84) transfer bound; (85) | proved | CORRECT | Triangle inequality. |
| Regime table, "frozen many-member rate unproved" | — | GAP | P107 proves ρ₀ = C/k + o(1/k) (count → 1 + C). |
| Opening: "P > 1 joint-width limit not established" | — | GAP (declared) | Numerical only: equal steps P = 4 trained ρ ≈ 0.030 flat D = 64 … 512; μP 0.046 / 0.036 / 0.033 / 0.026 / 0.021 / 0.023 at D = 16 … 512. |

No WRONG items. Two asymptotic claims need their regime stated ((65) drift, (77) kε ≫ 1).

## Reconciliation

- **c (D → ∞, F, V, P, k fixed, equal steps).** P106 and P117 agree. c = F c₁ + O(1), and c₁ is the Gaussian
  integral (3.3)–(3.7) = (44)–(48). At P = 1 it is μ²L₁²/L₂·T_V. c₁ has either sign and lies in [−ρ_r/(k−1), ρ_r].
  The p78 reading "c comes from a positive Hessian bias, ∝ F" survives only as "∝ F". The sign is not fixed.
- **Width with F ∝ D.** P117 4A/4B, checked at P = 1 frozen, give a Θ(1) limit. The p78 "law open" is closed there.
  For P = 4 trained the numerics show the same: a Θ(1) plateau (0.030 equal steps; μP 0.02 and still settling).
- **μP vs equal steps.** The direct B update's common sign(g) term is O(F/D) relative under equal steps and O(1) under
  μP. So under μP ρ = Θ(1) even at F fixed: K → A² as γ → 0. The p78/PR #276 law ρ = c/D holds only for equal steps
  with F/D → 0.
- **Many members, frozen.** P107: count → 1 + C, bounded. P117 (66) is weaker (ρ → 0) and consistent with it.
- **Many members, trained.** P117 6B: count ~ ρ_∞ k. The aligned gain is attained in exponent (P = 1 proved; P = 4
  p78 numerics).
- **Normalisation.** Two experts can anti-align (ρ < 0, count < 1). Many experts with sign updates and a trained
  stream: ρ_∞ > 0. With fixed-ε Adam and normalised scores the local velocities die once kε ≫ 1, and ρ → 0.

## The statement the engine should ship (`ALIGNED_ROUTED_PRODUCT`)

Keep `route.PRODUCT = Sum(DA_DB, GAIN)` (gain k): it is the exact upper bound, and it is attained in exponent in the
engine's own regime. Replace the statement text with:

> The weights' change × values' change over the k selected members is read as adding aligned (gain k). Its count
> 1 + (k−1)ρ lies in [0, k] exactly (k iff the members' products are equal). After one sign or first Adam step,
> selection held, η → 0:
> - **Gain k attained in exponent** (count Θ(k)) when a trained stream feeds both the scores and the values, at fixed
>   width as members grow (ρ → ρ_∞ ∈ (0, 1); P117 Thm 6B, proved at one position, numerical at more). Also, at fixed
>   k, under per-group μP rates as D, F → ∞ with F/D fixed: ρ → K/(K+J)·T_V > 0, constant in width (P117 Thm 4A/4B,
>   proved at one position with a frozen stream). Its growth in k is numerical (T_∞ ≈ 0.22 for k = 2 … 8; large
>   vocabulary) and falls with k at fixed V (softmax saturation).
> - **√k (count bounded)** with a frozen stream as members grow: count → 1 + C, C ∈ [−1, DT − 1] a fixed Gaussian
>   integral (P107). Also with equal steps, F fixed and D → ∞: ρ = c(F)/D, c(F) = F c₁ + O(1) (P106), so the count is
>   1 + O(kF/D).
> - **Neither (count may fall below 1):** normalised scores (two experts: ρ < 0 exactly) and the wide-stream
>   coefficient c₁, which has either sign (c₁ < 0 at A = V = P = 2). With normalised scores and fixed-ε Adam,
>   ρ → 0 once kε ≫ 1; no rate.
>
> Stated assumptions: one step from init; selection held; η → 0 (finite η not controlled: under μP a trained embedding
> gives the router a √D tangent, P117 §9.1, so η√D must be small); Gaussian init; i.i.d. tokens and labels. The gain k
> is therefore read as attained where the stream feeding scores and values is trained (or under μP rates), and
> as an upper bound elsewhere. The coefficients reading it are conservative there.

Specific corrections to PR #276's text:
- "ρ = c/D, c ∝ F from the loss Hessian alone": true only for equal steps with F fixed. Under μP ρ = Θ(1).
- "0 at P = F = 1": correct.
- c may be negative; drop any implication that c > 0.
- "with F ∝ D the law is open": closed at P = 1 (P117 4A/4B); Θ(1) numerically at P = 4.
- "0 when that stream is frozen": replace with "count → 1 + C, bounded (P107)".

## Lean candidates (each tied to shipped code)

1. `routed_count_bounds` with equality: 1 + (k−1)ρ = E‖Σ_e X_e‖²/EΣ‖X_e‖² ∈ [0, k], = k iff the X_e are equal. This
   is the theorem behind `route.PRODUCT`'s "upper bound" (P117 Thm 1). Finite sums.
2. `routed_count_gram` (P117 Thm 2): for X_e = Σ_i c_i Z_{e,i}, count = cᵀTc/cᵀQc and 0 ≼ T ≼ kQ. This is the
   matrix form engines need for per-group multipliers. Finite-dimensional linear algebra.
3. `rms_eps_radial_velocity` (P117 (73)): x = e(‖e‖²/D + ε)^{−½} ⇒ xᵀẋ = ε a⁴ eᵀė. It ties to the executed RMSNorm
   op (`torch_ops.py`): the radial stream velocity that drives the trained-stream alignment vanishes at ε = 0.
   Elementary calculus.
4. `normalised_two_member_anticorrelation` (P117 (69)): π̇₁ = −π̇₂ for two renormalised scores, hence a negative
   cross term. It ties to the route op's normalised weights (`SELECTED_MEAN_CENTERING` neighbours it).
5. `angular_count_bound` (P107 (7.1)–(7.3)): for T ∈ ℝ^{m×r}, U unit, 0 ≤ ‖TU‖² ≤ ‖T‖_F², so
   −𝒟 ≤ r E‖TU‖² − E‖T‖_F² ≤ (r−1)𝒟. The finite part of the frozen-stream count bound.
6. `bessel_degree_zero` (P106 (5.2)): ‖E[gB]‖² ≤ ρ_r E B² for B degree-0 homogeneous. It needs spherical
   measure; moderate.
7. Carried from p78: `reflection_odd_cross_zero` (now covers P106 Thm 1 via U ↦ −U, P107 (8.1), P117 (68)).

## Open gaps (givens for the next round)

1. **P > 1 joint-width limit with a trained stream.** Numerical only:
   - equal steps, P = V = 4, k = 2, F = D: ρ = 0.043 / 0.039 / 0.031 / 0.031 / 0.030 / 0.029 / 0.030 at
     D = 8 … 512;
   - μP: 0.046 / 0.036 / 0.033 / 0.026 / 0.021 / 0.023 at D = 16 … 512.
2. **μP with a trained embedding at finite η.** The router tangent grows (6.0 at D = 512 vs 1.6 at D = 16, P = 4),
   so η → 0 and finite η may disagree at width. The engine's executed check uses finite η.
3. **Value and sign of C at the engine's φ and P > 1** (P107 (4.6)). Frozen D = 2, V = 4, F = 2, P = 1 gives
   \|C\| ≲ 0.05.
4. **Limit in k of the μP joint-width ρ.** T_V falls with k at fixed V (T₄ = 0.029 / 0.015, T₆₄ = 0.18 / 0.13 at
   k = 2 / 8). T_∞ (V ≫ e^R) stays ≈ 0.22. Uniform k, V, D limits are unproved.
5. **Trained-stream ρ_∞ value.** Still drifting at k = 128–512 (0.034 at P = 1, 0.029 at P = 4).
6. **c₁'s sign map.** Positive at V = 4, 8 (κ = ½); negative at V = P = 2, κ = 1 for k = 2 … 128. No criterion is known.
7. **Adam with raw routing** (P117 §8: saturation scales do not cancel). Numerically it tracks sign at ε = 0.1:
   0.055 / 0.045 / 0.036 at k = 8 / 32 / 128.
8. **The engine's executed table** (D ≤ 32 < V = 64, η = 0.1) is still in no derived regime (p78 §11).
