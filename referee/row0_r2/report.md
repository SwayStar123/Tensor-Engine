# Row-0 referee, round 2: P103, P104, P105

**Inputs.** Prompts `pro_prompts/P10{3,4,5}_*.md` and answers `pro_answers/p10{3,4,5}.txt` on `pro-answers`. Givens:
`pro_answers/verify/p85.md` (R1–R3, F1–F3).

**Verdict.** All three answers are strong. Nothing they prove is wrong.

- **P103** (F1, averaged damped-Adam curvature): every claim checks. It closes P85's R2.
- **P104** (F2, rates under weak conditions): every claim checks. Its refutations of the literal targets are correct.
- **P105** (F3, sign without background): every claim checks. The m = 2 rate is ε log(1/ε). This settles the slope of
  0.93 behind P85's R1. One **GAP (G-105)**: the "explicit" m ≥ 3 coincident remainder (8.6)–(8.8) rests on a modulus
  Θ(A, r) that is not effective.
- **One referee-derived engine correction (E1).** P103 is at fixed u. With U ~ Gamma(d_v/2) and d_v = 2, the curvature's
  constant term gains (λ/2)Q₂τ²E d², where Q₂ = ∫(p − p₀)/s². Checked numerically below; not proved.

**Where things are.**
- Scripts: `referee/row0_r2/{gauss,mpcache,p103,p103_matrix,p104,p105,fixtures}.py`. They reuse
  `tools/referee_p85/common.py` (branch base `cl-referee-p85`). `python -m referee.row0_r2.p104 <part>…` runs selected
  parts.
- Logs: `referee/row0_r2/logs/`: `p103`, `p103_matrix`, `p104_a` (coincident, counterexamples, mass term), `p104_b`
  (independent, damped Adam), `p104_c` (lower bounds), `p104_randomU`, `p105`, `p105_m3`, `fixtures`. Every check log
  ends in `0 FAIL`.
- Each check compares a quadrature or Monte Carlo value against the answer's stated formula or bound. Each one could fail.

**Method.**
- **Law of s.** The spherical law of s = βq·k: d_k = 8, β = 0.7 (second and third channels: d_k = 8, β = 0.5; d_k = 5,
  β = 0.6). It is C² at 0 with p(0) > 0 and ω < ∞.
- **Kernel.** u = 1.3 (other channels 0.8 and 1.1). Damping η = ½.
- **Precision.** 30–40-digit mpmath quadrature, with breakpoints at the kernel decades, the ε^{1/3} switch radius and
  every kink. The Mellin coefficients run at 110 digits, because t²D₀ − At log t cancels log₁₀ t digits.
- **Gaussian deficits.** D₀ and D₂ in closed form through the Goodwin–Staton integral, checked against direct quadrature
  to 1e-38.
- **Monte Carlo.** Monte Carlo cannot resolve rates at ε ≤ 1e-6. It validates every reduction the quadrature rests on,
  at ε = 1e-3…1e-4: the Gaussian averaging (12), the tensor identity (57) and the threshold identity (3.1).
- **Rates.** Orders are least-squares slopes over ε = 1e-8…1e-12. Coefficients are the ratio measured/predicted, which
  must approach 1 monotonically.

**Harness bugs found and fixed** (none were the answers'):
- cancellation in p − p₀ at tiny s under s^{-j} weights;
- an endpoint singularity w^{ν−3/2} in the Gamma tail;
- Φ(z) = 1 − √(1 − z^{2/3}) underflowing at z^{2/3} ~ 1e-2000;
- a missing breakpoint at the √-kink s₁ = √(ε(1 − r)/(r u₁)) of the m = 2 sign row. This one matters for the engine
  (fixtures, below);
- a factor 2 in my T_δ, after which the random-U check was rebuilt to compute the nonlinear part by direct (u, s)
  quadrature;
- over-tight tolerances that ignored the answers' own next-order terms;
- precision loss in the m = 3 interaction integral, which needs more than log₁₀(1/ε) digits;
- mpmath's tanh-sinh rule caching nodes for every distinct interval. Two runs were OOM-killed until
  `mpcache.trim` capped it.

## P103: averaged coincident damped-Adam curvature

Scalar: five (σ_a, σ_b, ρ) cases:
- A (1, 0.7, 0.3);
- B (0.6, 1.2, −0.8);
- C (1, 0, 0);
- D (½, ½, 0);
- E (1, 0.7, −1).

Matrix: K = 3, τ = 1, ℓ₁ = (1, −½, −½), ℓ′ = (0.3, 0.5, −0.8) or 0, d ~ U[−½, 3/2].

| Claim | Label | Verdict | Evidence |
|---|---|---|---|
| (12) average over (a, b) first: Q = ∫pK²[1 − D₀(v(K))] | proved | **CORRECT** | MC at fixed t, 4e6 draws: max 1.8 SE. Full MC over (s, a, b) at ε = 1e-3, 1e-4 (2e7 draws): within 4 SE in A, B, E |
| (13)–(15) D₀, D₂ asymptotics; e₀ ∈ [0, 3η²/w²], e₂ ∈ [−3η²/w², 0], \|e′\| ≤ 6η²/w³ | proved | **CORRECT** | Grid w = 1e-3…1e7, η = ½ and 2: no sign violation. Max ratio to bound 1.0 (tight as w → ∞). (17) to 1e-10 |
| (23)–(25) kernel integrals; ∫K log K = [log(1/ε) + 6(log 2 − 1)]/√u | proved | **CORRECT** | To 1e-25 |
| Lemma 3.4: (27)–(32) | proved | **CORRECT** | ∫q*(\|x\|^{-3}) = 21/2 and (32) to 1e-15. Envelopes (34): \|R_a\|/(C_a q*) ≤ 0.24, t\|R_a′\|/L_a ≤ 0.018 |
| (2)–(5) S_ε = (3πp₀/8√u)ε^{-½} − (2cηp₀/σ_a√u)[log(1/ε) + 2 log(σ_a/η) + 7 log 2 − 7 − γ]; σ_b, ρ absent | proved | **CORRECT** | Q − S has order ε^{1/3} (slopes 0.329–0.340) in all five cases, ρ = −1 included. \|Q − S\|/bound(5) ≤ 0.090 |
| (6)–(11) next term −p₀J_aε^{1/3}/√u, remainder O(√ε) | proved | **CORRECT** | (Q − S)/(−p₀J_aε^{1/3}/√u) = 1.019, 0.988, 1.006, 1.002, 0.993 at 1e-12, converging like ε^{1/6}. Remainder slopes 0.487–0.498. \|E\|/bound(11) ≤ 0.013 |
| (8) \|J_a\| ≤ 21C_a/2 | proved | **CORRECT** | J_a = 1.662, 15.30, 2.613, 8.115, 5.631, each far below its bound |
| §4.1 boundary layer a = √ε y; spatial layer s ~ ε^{1/3} | proved | **CORRECT** | (39) is exact algebra |
| (42) J_a at b = 0 = (16πζ/3√3)(η/σ_a)^{5/3} | proved | **CORRECT** | 2.61291050610347 both ways |
| (45) J_a > 86/135 at σ_a = σ_b = η, ρ = 0 (so the ε^{1/3} term cannot vanish) | proved | **CORRECT** | J_a = 8.1154; J₀ − J_a = 0.180 ≤ 94/135 |
| (57) E_C[CCᵀ(1 − ψ²)] = τ²[D₀(I − P_L) + D₂P_L] | proved | **CORRECT** | MC 4e6 draws, two L: max 2.9 SE |
| (48) matrix S: isotropic lead; log only along T = I − P; P-constant −4cτηp₀m₁/(λ√u); ℓ′ absent | proved | **CORRECT** | P-part of Q − lead at 1e-12: −1.03915 (ℓ′ ≠ 0) and −1.03916 (ℓ′ = 0), against −1.03929, flat from 1e-8 (no log) |
| (49)–(50) ‖Q − S‖ = O(ε^{1/3}) | proved | **CORRECT** | Slopes 0.327 and 0.336. ‖·‖/bound ≤ 0.074 |
| (51)–(56) next matrix term −(p₀/√u)ε^{1/3}E[\|d\|^{1/3}J_{sgn d}], O(√ε) remainder, no negative moment of d | proved | **CORRECT** | Remainder slopes 0.499 and 0.504. ‖·‖/bound(56) ≤ 0.0063 |
| (53), (58) | proved | **CORRECT** | ‖J_σ‖ ≤ 4.1 vs 204 and 27. Envelope ratio ≤ 0.215 |
| (75)–(76) at ℓ′ = 0: J_± = (16πζ/3√3)η^{5/3}τ^{1/3}λ^{-5/3}(T − ⅔P) | proved | **CORRECT** | Entrywise to 4e-16 |
| §8 degenerate cases (σ_a = 0, τ = 0, ℓ₁ = 0, K = 1) | proved | **CORRECT** | Exact by inspection; (79) is (48) with T = 0 |
| (80) relative-error certificate for the leading term | proved | **CORRECT**, tight | LHS/RHS ≤ 0.9999. Its first term is the omitted log term itself |

No failing step. P103 closes P85's **R2**:
- the averaged curvature is ε^{-½}Q₀ − c₁ log(1/ε) + const + O(ε^{1/3});
- c₁ = 2cηp₀/(σ_a√u) (matrix: a\*p₀m₁T/√u);
- the boundary layer in a is |a| ~ √ε.

## P104: gain rates under weak anticoncentration and small d_v

The coincident gain uses b = −1 with a ~ CDF t^γ on (0, 1), so H(t) = t^γ exactly. It is also checked with b = −|N(0, 1)|
(random b) and with the Pareto, log-tail and Cesàro laws of §7. The independent gain uses a = 1, b = −Y with
Y ~ t^κ, so F(t) = min(t, 1)^κ. U is fixed (u = 1.3) or Gamma(ν, λ = ν).

| Claim | Label | Verdict | Evidence |
|---|---|---|---|
| (1.4) Adam = sign averaged over Z_η | proved | **CORRECT** | Verified in P85 (3.12) |
| (2.2)/(8.3) exact identity: μ_ε − μ₀ = H₀(𝒜_ε − 𝒜₀) − 2E[K H(1/K)], density error ≤ 2ωM_Vδ/(3√3u) | proved | **CORRECT** | Against direct quadrature over a of ∫pK sign(b + aK): agree to 1e-15 |
| (2.3) tail transform | proved | **CORRECT** | Underlies the Cesàro check (7.1) below |
| (2.7)–(2.10) γ < ⅔: −(2p₀c/√u)B(1 − 3γ/2, ½)ε^{γ/2}, remainder (2.9) | proved | **CORRECT** | γ = 0.3: slope 0.149; ratio 0.947 → 0.998; \|R\|/bound ≤ 0.18. γ = 0.5: slope 0.242; ratio 0.73 → 0.94, converging like ε^{1/12} as (2.9) says; ≤ 0.36 |
| (2.11)–(2.14) γ = ⅔: −(2p₀c/3√u)ε^{1/3} log(1/ε), remainder O(ε^{1/3}) | proved | **CORRECT** | (μ − μ₀ − lead)/ε^{1/3} = −6.0872…−6.0909, constant over 1e-7…1e-12. \|R\|/bound(2.13) ≤ 0.78 |
| (2.15)–(2.17) γ > ⅔: −(2p₀/√u)E[W\|B/a\|^{2/3}]ε^{1/3}, remainder δ^γ | proved | **CORRECT** | γ = 0.8: slope 0.324; ratio 0.91 at 1e-12 (approaching like ε^{(γ−⅔)/2}); ≤ 0.40. γ = 1: slope 0.3333; ratio 0.99997; ≤ 0.029 |
| (2.18) moment form, r ∈ (⅔, 4/3] | proved | **CORRECT** | Re-derived: \|Φ − ½z^α\| ≤ ½z^r on both sides of z = 1 |
| (6.3) the signed coefficient c_C = E\|B\|^γ c₊, not Pr(\|a\| < t) | proved | **CORRECT** | b = −\|N(0,1)\|, γ = 0.5 and ⅔: within (2.9)/(2.13), ratios 0.82 → 0.94 and 1.53 → 1.27, approaching 1 at the predicted rates |
| §7.1 gain ≡ 0 under (a, b) → (−a, −b) | proved | **CORRECT** | Symmetry |
| §7.2 order 1 independent of γ | proved | **CORRECT** | μ_ε = 1/√(u + ε) to 1e-20 |
| §7.3 a uniform conditional exponent does not control heavy b: ε^{κ/2} | proved | **CORRECT** | Pareto κ = 0.4: ratio to the (2.10) prediction 0.884 → 0.954 → 0.982; \|R\|/bound ≤ 0.24 |
| §7.3 no polynomial rate (log tail) | proved | **CORRECT** | μ₀ − μ_ε = 0.664, 0.261, 0.159 at 1e-4, 1e-8, 1e-12, above the lower bounds 0.357, 0.196, 0.135 |
| §7.4 independent heavy a: order ε^κ | proved | **CORRECT** | Re-derived the CDF |
| §7.5 / (7.1) under ≍ only a log-Cesàro average exists; no limiting critical coefficient | proved | **CORRECT** | δ = 1e-10…1e-3000: T/(δ^{⅔} log 1/δ) = 0.429, 0.330, 0.279, 0.305, 0.371, 0.391 against (1/3)[1 + (sin log L − cos log L)/8] = 0.373, 0.315, 0.274, 0.304, 0.370, 0.391. \|·\|/bound(7.1) ≤ 0.81 |
| (8.1) a = X²: −(2p₀/√u)B(¼, ½)ε^{¼} + O(ε^{1/3}) | proved | **CORRECT** | (μ − μ₀ − lead)/ε^{1/3} = 7.665, 7.657 |
| (3.8)–(3.9), (8.2) mass term D_ν ε^{ν−½}, D_ν = C_ν Q_{2ν}; **no log at ν = 1** | proved | **CORRECT** | ν = 1, 0.75, 0.6, 5/6: \|rem\|/bound ≤ 0.23. Remainder slopes 0.93–0.95 > ¾. At ν = 1 the remainder after 2λQ₂√ε is ε^{0.95}: no √ε log term |
| (3.4)–(3.7) random-U decomposition, density–sign remainder o(ε^{ν−½}) | proved | **CORRECT** | a ~ N(0,1), b ~ N(0, 0.8²), V = sign a, ν = 1, 0.75, 5/6. The exact μ_ε − μ₀ is computed by (u, s) quadrature. \|exact − (−4p₀mT_δ + H₀D_νε^{ν−½})\|/bound(3.5) ≤ 0.21 over ε = 1e-4…1e-12 |
| (3.11)–(3.12) rate ε^{min(⅓, γ/2, ν−½)}; at ν = 5/6 the coefficients add, no log | proved | **CORRECT** | exact/(−2p₀mE[W\|B/a\|^{⅔}]ε^{1/3} + H₀D_νε^{ν−½}) at 1e-12: 0.99942 (ν = 1), 0.99905 (0.75), 0.99840 (5/6), approaching 1 monotonically. Slopes 0.351, 0.255, 0.332 against 1/3, 1/4, 1/3 |
| (4.1)–(4.3) independent exact reduction and radius r_ε | proved | **CORRECT** | Elementary; used as the computation |
| (4.7)–(4.8) κ < ⅓: 2c m_{3κ/2}P_{3κ}ε^κ | proved | **CORRECT** | κ = 0.2, fixed u: ratio 0.74 → 0.977, ≤ 0.074 of bound. ν = 1: ratio 0.80 → 0.968, ≤ 0.067 |
| (4.9)–(4.11) κ = ⅓: (4cp₀m/3)ε^{1/3} log(1/ε), remainder C_crit ε^{1/3} | proved | **CORRECT** | Fixed u: ratio 0.975 → 0.993, ≤ 0.0068 of bound. ν = 1: ratio 0.75 → 0.87 (1/log approach), ≤ 0.091 |
| (4.15)–(4.17) κ > ⅓: 4p₀mE[WQ^{-1/3}]ε^{1/3} | proved | **CORRECT** | κ = 0.6 and 1, fixed u and ν = 1: ratios 0.995–0.99998 at 1e-12, ≤ 0.079 of bound |
| (4.21) matching lower bounds | proved | **CORRECT** | B_ε/(lower bound) = 41…244 |
| (5.1)–(5.4) product expansion; critical log coefficient 8cp₀²m²/3 | proved | **CORRECT** | Algebra re-derived |
| (5.5)–(5.7) Adam removes the small-b singularity: ε^{1/3} with 4p₀mE[1{aB<0}\|a/B\|^{1/3}] | proved | **CORRECT** | b = −Y with Y ~ t^{0.2} (sign: ε^{0.2}), B = b + Z_η. (B_ε − B₀)/lead = 0.99499, 0.99963, 0.999965 at 1e-6, 1e-9, 1e-12. (5.5) bound: max ratio 0.83 |
| (6.1)–(6.6) translation of the amplitude conditions | proved | **CORRECT** | Re-derived. (6.6) is the Gaussian conditional |
| §8 sharpness of ν < 5/6; ν = 1 has no log | proved | **CORRECT** | p uniform: Q_{2ν} = −1/(2ν − 1) re-derived |

None fails. The "conjecture" ε^{min(⅓, γ/2)} is true under the ratio-tail hypotheses. The answer correctly shows that
Pr(|a| < t | b) ≍ t^γ alone does not imply it: heavy b (§7.3), cancellation (§7.1) and an oscillating log-Cesàro
coefficient (§7.5) are each counterexamples.

## P105: sign descent with no background

m = 2: s₁ ~ (d 8, β 0.7, u 1.3), s₂ ~ (d 8, β 0.5, u 0.8); a = (1, −0.6), (1, −1.7), (−0.8, 0.5), plus equal and
same-sign cases. m = 3 adds s₃ ~ (d 5, β 0.6, u 1.1) with a = (1, −0.6, 0.45).

| Claim | Label | Verdict | Evidence |
|---|---|---|---|
| Thm 1: F_ε → F₀ = E sign(Σa_r u_r^{-3/2}\|s_r\|^{-3}); modulus (1.1) | proved | **CORRECT** | Mean-value bound re-derived |
| (1.2) ω follows from the local hypotheses | proved | **CORRECT** | Re-derived |
| Thm 2: admissible densities give F_ε − F₀ ~ −1/(2 log²(1/ε)); no universal rate | proved | **CORRECT** | (F − F₀)·2 log²(1/ε) = −1.129, −0.960, −0.974, −0.990, −0.997, −0.999 at ε = 1e-4…1e-300. (2.3) and (2.4) hold. Mass 1, ω₁ = 7.64 ≤ 24 |
| "stronger impossibility" (bump construction) | proved | **CORRECT** | Weights re-derived: 2·¼·2^{2−2n} = 2^{1−2n} |
| (3.1) exact threshold reduction; equal \|a\| ⇒ F_ε ≡ F₀; same signs ⇒ constant | proved | **CORRECT** | MC 4e6 draws: 0 mismatches; F_ε agrees within 1 SE. Equal magnitudes: \|F_ε − F₀\| < 1e-25 |
| Thm 4 (3.5)–(3.9): F_ε − F₀ = Aε log(1/ε) + Bε + o(ε), A = 2σp₁p₂(u₁u₂)^{-½}[(\|a₁\|/\|a₂\|)^{⅓} − (\|a₂\|/\|a₁\|)^{⅓}], B via C_* (3.3) | proved | **CORRECT** | All three pairs: the remainder after both terms has slope 1.953–1.954. remainder/(Bε) at 1e-12 = 3e-10, 1e-10, 1e-10. C_* is independent of L to 1e-15 |
| Prop 5 (3.13): not O(ε) | proved | **CORRECT** | \|F − F₀\|/(ε log 1/ε) at 1e-12 = 1.993, 2.052, 1.837 vs \|A\| = 1.989, 2.067, 1.829 |
| "Slope 0.93 is ε log(1/ε)"; secant 1 − log 2.5/(6 log 10) = 0.93368 | heuristic / numerical | **CORRECT** | Secant slopes over 1e-4…1e-10 of the exact F − F₀: 0.9339, 0.9327, 0.9343 |
| Lemma 6 pairwise additivity (4.4) | proved | **CORRECT** | a = (1, −0.6, 0.45), h = 1e-1…1e-6, τ = 0, 0.01, 0.3: \|𝒜(h, τ)\|/(C_Ah²) ≤ 0.052 (C_A = 186) |
| Thm 7 (5.1)–(5.2) general m: C_F = pair sum; explicit R_F (5.5) under bounded-BV laws | proved | **CORRECT** | m = 3: (F − F₀)/ε − C_Fε log(1/ε) = 3.79, 3.50, 3.47, 3.17 over 1e-4…1e-10 (C_F = 0.947). A 10% error in C_F would drift 1.3, so this check resolves C_F to ~5%: 2-D quadrature noise at dps 15. \|·\|/R_F ≤ 1.7e-4, so R_F = 21760 is valid but very loose |
| Thm 8 (6.6)–(6.7): T_ε = σc₁ − 2σc₁√ε Σ_O c_jJ(β_j²) + O(ε log) | proved | **CORRECT** | Three pairs, including \|a₁\| = \|a₂\| (J(1) = 1): \|R\|/bound(6.7) ≤ 0.032. (6.1) = (6.2) to 1e-20 |
| Thm 9 (7.3), m = 2: ε log(1/ε) coefficient σp₁″(0)/(2u₁^{3/2}) | proved | **CORRECT** | Fit of (T − c₁ − √ε term)/ε = A′ log(1/ε) + B′ + √ε(C′ + C″ log): A′ = −5.00905, −5.00910, +5.00919 against ∓5.00877 (6e-5 relative). The ε^{3/2} log terms carry coefficients ~300, so the fit resolves A′ to ~1e-4 |
| Thm 9 (7.2)/(7.4)/(7.9), m = 3: interaction c₁Q_*S₂ | proved | **CORRECT** | With b₂ < 0 < b₃ the defect is exactly 𝒜 = 2Pr(1 + Y₂ < 0 < 1 + Y₂ + Y₃), a 1-D integral. 𝒜(h, 0)/(2Q_*S₂h²) = 0.930, 0.99911, 0.999989, 0.9999999, 1.0000000 at h = 1e-1…1e-6. V_ε/ε at ε = 1e-8, 1e-12, 1e-16, 1e-22 has local slopes in log(1/ε) of 12.26094, 12.26095, 12.26095 against c₁Q_*S₂ = 12.26095. A 35-digit spot check (not in the logs) extends this to 1e-26 and 1e-30: slopes 12.2595 and 12.2610 |
| (7.4)–(7.7) pair integral = 2Q_* (opposite or both negative), 0 (both positive) | proved | **CORRECT** | Opposite and both-negative: 1.36892681195 = 2Q_*. (7.7) and J₋ = 1 − Q_* to 1e-15 |
| (8.1)–(8.4) self-mass remainder; m = 2 refined remainder O(ε) under Dini | proved | **CORRECT** | Covered by the Thm 9 fit (B′ finite, no residual log drift) |
| (8.5)–(8.8) explicit m ≥ 3 interaction remainder | proved | **GAP (G-105)** | See below |
| Prop 10: C² alone allows ε log log(1/ε) after the log term | proved | **CORRECT** | (I − ε log log)/ε = −1.09…−1.218 over 1e-4…1e-300, bounded |

### G-105: the m ≥ 3 coincident remainder is not effective

- **Failing step.** (8.6)–(8.8) bound the interaction remainder by H_int(ε; A, r). H_int contains
  Θ(A, r) = sup_{h ≤ √2 r, τ ≤ 1/(1+A²)} |𝒜(h, τ)/h² − C₂|, the deviation of the very quantity being expanded. The
  proof shows Θ → 0, through the measure convergence of (7.4), but gives no rate. So "(8.8) is a complete explicit
  remainder" is true only as a modulus. For m ≥ 3 the engine cannot certify o(ε log) from it.
- **Corrected statement.** For m ≥ 3, T_ε = σc₁ − 2σc₁√ε Σ_O c_jJ(β_j²) + O(ε log(1/ε)) with the explicit constant of
  (6.7). This is effective. The ε log coefficient f₁″(0)/4 + c₁Q_*S₂ holds with an o(ε log) remainder of unspecified
  rate. Bounded-BV laws (Theorem 7's hypothesis) should give an O(ε) rate for 𝒜(h, τ)/h² − 2Q_*S₂ by the same
  transport argument as (5.7)–(5.8). That is a given, below.
- **Engine impact.** None for m = 2 (S₂ = 0, (8.4) explicit). For m ≥ 3 the √ε form is effective, the ε log form is not.

## Engine consequences

**E1 (referee-derived): random U shifts P103's constant at d_v = 2.**
- E_U K² = ε^{ν−1}|s|^{-2ν}λ^ν U(ν, ν − 2, λε/s²) (Tricomi).
- So E_U ∫(p − p₀)K² → λ^ν Γ(3 − ν)/Γ(3) · Q_{2ν} ε^{ν−1} when Q_{2ν} converges.
- At ν = 1 this is an O(1) constant (λ/2)Q₂. Measured: −6.11213, −6.12212, −6.12244 at 1e-6, 1e-9, 1e-12, against
  (λ/2)Q₂ = −6.12245.
- In the curvature, ψ² → 1 where U ~ ε/s², so the U-averaged constant of (2)/(48) gains +(λ/2)Q₂ (scalar) or
  +(λ/2)Q₂τ²m₂ I (matrix) at d_v = 2.
- At d_v = 3 the density term is √ε log(1/ε). From d_v ≥ 4 it is O(√ε). The ε^{-½}, log and ε^{1/3} coefficients
  average with E U^{-½}, which is finite for d_v ≥ 2.

**E2: which limit forms are usable.** Measured relative errors at the actual ε, from the fixtures (log `fixtures.log`):

| Quantity | Form | 1e-4 | 1e-6 | 1e-8 | 1e-10 |
|---|---|---|---|---|---|
| Curvature Q_ε (P103, case A) | leading ε^{-½} only | 5.7% | 0.85% | 0.12% | 0.015% |
|  | S_ε (three terms) | 9.2e-4 | 1.7e-5 | 3.3e-7 | 6.8e-9 |
|  | S_ε + ε^{1/3} term | 2.3e-4 | 2.5e-6 | 2.6e-8 | 2.6e-10 |
| Gain μ_ε with background (P104, Gaussian a, b, fixed u) | μ₀ | 4.2% | 0.87% | 0.19% | 0.04% |
|  | μ₀ + Γε^{1/3} | 1.2e-4 | 1.1e-5 | 7.5e-7 | 3.9e-8 |
| Sign without background, F_ε − F₀ (P105, m = 2) | F₀ (absolute error / \|F₀\|) | 6.8e-3 | 1.0e-4 | 1.4e-6 | 1.7e-8 |
|  | F₀ + Aε log + Bε (rel. error of F − F₀) | 5.0e-5 | 5.0e-7 | 5.0e-9 | 5.0e-11 |
| Coincident T_ε (P105, m = 2) | T₀ = σ2p₁(0)/√u₁ | 5.9% | 0.58% | 0.058% | 0.006% |
|  | T₀ + √ε term | 2.1e-3 | 1.2e-5 | 2.7e-8 | 6.3e-10 |

- **Curvature (P103).** The three-term limit form S_ε is usable: below 2e-5 relative error for ε ≤ 1e-6. This holds at
  fixed u, or U ~ Gamma with d_v ≥ 4; at d_v = 2 add E1's constant. Even the leading term alone is within 1% at
  ε ≤ 1e-6. This reverses nothing in P85: P85 concerned the gain.
- **Gain with background (P104).** μ₀ alone stays unusable at 1% for ε ≥ ~1e-7 (P85 R3 stands). The one-term-corrected
  form μ₀ + Γε^{1/3} is accurate to 1e-5 at 1e-6 here. Its certified bound remains loose (P85 R3), so quadrature at the
  actual ε stays the default. P104 changes which assumptions the rate needs, not that conclusion.
- **Sign without background (P105).** F₀ is usable (1e-4 relative at 1e-6). T₀ + √ε term is usable (1e-5). This
  confirms P85's R1 corrected limit and fixes its rate at ε log(1/ε), coefficient (5.2).

**E3: stated assumptions (`assumptions.py`).**
- **`ROW0_COEFF_ANTICONC` (replace).** Replace E|a₁|^{-5/6} < ∞ with the ratio moment
  E[|V| 1{aB<0} |B/a|^{2/3}] < ∞ (coincident) or E[|V| 1{aB<0} |a/B|^{1/3}] < ∞ (independent). That gives the
  ε^{1/3} leading term with o(ε^{1/3}). For an explicit remainder δ^r, assume the same with exponent r ∈ (⅔, 4/3], per
  (2.18). Without it the order is ε^{γ/2} (γ < ⅔) or ε^{1/3} log (γ = ⅔), and under ≍ only, no coefficient exists
  (§7.5).
- **`ROW0_DV`.** d_v ≥ 2 suffices for every gain limit. At d_v = 2 the gain gets an extra H₀·2λQ₂√ε with no log, so the
  rate stays ε^{1/3}; the curvature constant gets E1.
- **`ROW0_DAMPED_INDEPENDENT`.** For damped Adam, E[|V||a|^{1/3}] < ∞ alone gives the independent ε^{1/3} rate. The
  small-b exponent is irrelevant at fixed η (5.5)–(5.7).
- **`ROW0_NO_BACKGROUND_LAW`.** The ε log(1/ε) rate with coefficient (5.2) needs a bounded, bounded-variation law of
  √u|s|. This holds for d_k ≥ 3 at a fixed head. d_k = 2 (arcsine edge) has only convergence (Thm 1) plus the lower
  bound (3.13).

**E4: quadrature-test fixtures** (exact values, 30 digits; law d_k = 8, β = 0.7, u = 1.3, η = ½; full rows in
`logs/fixtures.log`):

| Fixture | ε = 1e-6 | ε = 1e-10 |
|---|---|---|
| Q_ε, σ_a = 1, σ_b = 0.7, ρ = 0.3 | 1490.79832929589582 | 150330.718723989042 |
| μ_ε, a ~ N(0,1), b ~ N(0, 0.8²), V = sign a (μ₀ = 2.55246846447726949) | 2.53049867204249476 | 2.55144757558873947 |
| F_ε − F₀, a = (1, −0.6), second channel β = 0.5, u = 0.8 (F₀ = −0.27210279810212473) | 2.75770306751e-5 | 4.59001270421e-9 |
| T_ε, same pair | 2.53782658966140424 | 2.55232174669121132 |

**Breakpoint for the m = 2 sign row.** When |a₂| < |a₁|, the sign row has a √-kink at s₁ = √(ε(1 − r)/(r u₁)),
r = |a₂/a₁|^{2/3}. Without that breakpoint my quadrature's ε coefficient was off by 0.4–0.9% while the log coefficient
looked right. The engine's quadrature must place it, alongside P85's three scales.

## Lean candidates (each tied to an engine computation)

1. **`gaussian_tensor_deficit`** (P103 (12), (57)). E_C[CCᵀf(C·L)] = τ²[E f(τ‖L‖Z)(I − P_L) + E[Z²f(τ‖L‖Z)]P_L]. It
   reduces the engine's Gaussian average in the matrix curvature to two 1-D integrals.
2. **`kernel_log_moment`** (P103 (23)–(25)). ∫K log K = [log(1/ε) + 6(log 2 − 1)]/√u. It fixes the curvature's log and
   constant coefficients.
3. **`residual_mellin_transform`** (P103 Lemma 3.4, (27)–(30)). The generic ε^{1/3} lemma behind J_a, J_σ and P85's J
   coefficients, with its √ε remainder.
4. **`sign_disagreement_identity`** (P104 (2.2)–(2.3), (4.1)–(4.3), (8.3)). The exact tail transforms: the test oracle
   for the coincident and independent rows.
5. **`gamma_mass_expansion`** (P104 (3.8)–(3.9)). D_ν ε^{ν−½} with remainder ε^{3/4}, and no log at ν = 1. It backs the
   d_v ≥ 2 guard.
6. **`pair_threshold_reduction`** (P105 (3.1)). sign(a₁K₁ + a₂K₂) = σ sign(Z₂² − Z₁² + h). Pure real algebra; it gives
   the engine's exact 1-D reduction of the m = 2 row.
7. **`sign_limit_modulus`** (P105 Thm 1, (1.1)). |F_ε − F₀| ≤ 2P(|H₀| ≤ (3/2)εW). Elementary; it is the only
   distribution-free certificate for using F₀.

## Open gaps (givens)

- **G1 (E1).** Prove the U-averaged curvature expansion for Gamma(d_v/2) U with explicit remainder:
  - d_v = 2: the constant +(λ/2)Q₂ (scalar) or +(λ/2)Q₂τ²m₂ (matrix), with an O(ε^{1/3}) remainder;
  - d_v = 3: the √ε log(1/ε) term.
  Numerics above support d_v = 2; nothing is proved.
- **G2 (G-105).** An effective rate for 𝒜(h, τ)/h² → 2Q_*S₂ under bounded-BV laws. That gives an O(ε) remainder for the
  m ≥ 3 coincident expansion.
- **G3.** Averaging P105 over the engine's random coefficients a_r (class projection × multiplier) and heads (β, U).
  Theorem 7 needs ε ≤ min_i |a_i|^{2/3}, and R_F grows like Σ|a_i|^{-2/3}|log|a_i||. The averaged rate εlog(1/ε) with
  coefficient E C_F(a) needs E|a|^{-2/3}log < ∞ plus control of the small-|a_i| region. Not done.
- **G4.** d_k = 2 in P105: the √u|s| law is unbounded at the support edge, so (3.2) and Theorem 7 fail. Only convergence
  and the lower bound (3.13) hold. A rate under an integrable edge singularity is open. A random β per head may smooth
  it.
- **G5.** P103 for m > 1 training positions (the multichannel curvature), and with the multiplier in d² correlated with C
  (the §5.2 mechanism of P85). Not covered.
