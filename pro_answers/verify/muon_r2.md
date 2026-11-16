# Muon batch/duration rule, round 2: referee report on P99, P100, P101, P102, P116

Scripts and raw outputs are in `referee/muon_r2/` on `cl-referee-muon-r2`. All checks use float64, the exact quintic
(3.4445, −4.7750, 2.0315) with K = 5, and exact fractions wherever an answer claims rationals. The EngineOptimizer runs
use PR #249's branch (`claude/muon-hyperp-batch-duration-1fr6ym`) and its harness (`experiments.fuzz.optimum.slope`).
"rms units" means J·√tr Σ.

## Summary

- **The theory now predicts Δ_NL, once one input is corrected.** P99's first-order formula (29) predicts the measured
  nonlinear excess at β = 0.95 and its near-absence at β = 0.5. Its own input R is wrong, though: R needs the
  **long-run** (Green–Kubo) update covariance of P116 (40), not the one-step one.
  - With the marginal S, the predicted contraction is z₀ = 6.13 at K₀ = 512. With the long-run S_LR it is 2.81–2.91.
    The exact linear surrogate actually reaches z = 3.00. At K₀ = 2048 / 8192 the long-run z₀ is 4.25 / 5.67 against
    4.40 / 5.79 realised.
  - Prediction against measurement (shipped EngineOptimizer minus a paired linear surrogate, 3 seeds per cell):

    | β | K₀ | predicted Δ (long-run R) | measured Δ_NL | P99 literal (marginal S) |
    |---|---|---|---|---|
    | 0.95 | 512 | +0.100 | **+0.072 ± 0.009** | +0.053 |
    | 0.95 | 2048 | +0.075 | **+0.070 ± 0.003** | +0.043 |
    | 0.95 | 8192 | +0.057 | **+0.092 ± 0.017** | +0.036 |
    | 0.95 | 32768 | +0.046 | **+0.049 ± 0.001** | +0.031 |
    | 0.5 | 512 | +0.006 | **+0.008 ± 0.011** | +0.006 |
    | 0.5 | 2048 | +0.004 | **+0.010 ± 0.003** | +0.004 |
    | 0.5 | 8192 | +0.003 | **+0.010 ± 0.006** | +0.003 |

  - The magnitude and the β-dependence are right. The mechanism is the mean response at the run's *initial* filtered
    SNR, which is ρ² larger at β = 0.95: A = ρ²·d·r₀² is 21.1 at β = 0.95 against 1.10 at β = 0.5.
  - **The slow decay is real.** From K₀ = 2048 to 32768 the measured excess falls 0.070 → 0.049; first order
    predicts 0.075 → 0.046. The prompt's "does not decay with K" came from the noisy 8192 cell (0.092 ± 0.017, 2σ above
    the prediction) and from K₀ = 512, where first order overshoots (0.100 against 0.072) because A·κ·B reaches 0.6.
    So P99's "Δ → 0 like κA/log K" holds on the shipped optimizer, with the corrected R.
- **Δ is a function of B/D, which P116 denies.** Confirmed on the shipped optimizer: fixed_batch Δ_NL = −0.019 ±
  0.004 against a predicted −0.020, the opposite sign to fixed_tokens. In the engine's family (iso-horizon force
  scaling H ∝ D^-½, fixed β, ε co-scaled), the SDE limit forces η* = √(B/D)·G(B/D). P116's "no universal B^{½+Δ}D^{−½−Δ} law" (§1.2, (5)) is
  correct for **fixed** curvature, where η* ~ log D / D. It is not about the engine's declared family. P99 Corollary 2
  and P100 (2) make the same point for fixed curvature.
- **Prompt errors found.** These are things the prompts stated as known facts:
  - The 8×8 rank-one cubic coefficient is **−0.0423**, not −0.0391. The Hermite definition gives −0.04225 ± 0.00006;
    P102's spectral formula gives −0.04233. An amplitude fit gives a biased −0.038.
  - The "rigorous 2×2 counterexample Σ_δ = ½vec(I)vec(I)ᵀ + δI" is misstated. That law is **positive** at κ = 1000
    (pathwise and Stein Monte Carlo agree, least eigenvalue +1.08 in rms units). The refereed counterexample's
    dominant plane is the traceless symmetric matrices (P82 report).
- **New counterexamples at sizes the engine meets.**
  - **An independent-entry 64×64 law with j₀₀·rms = −1.20 ± 0.01.** It is a "cross" with arms in an h-decreasing
    window. The earlier one was 513×513 with −0.0023.
  - **Rank-one cubic coefficient positive at 12×192.** k_rank1 = +4.9·10⁻⁴; P102 proves it only for n ≥ (1564³·11⁷⁸¹)².
- **A scalable check exists for one law family.** P116's per-entry certificate (28) for independent-entry and K-FAC
  laws certifies the isotropic 64×64 law at N = 10⁴. A variance-adaptive version also **refutes** the 64×64 cross law
  at N = 10⁵, where P116's own radius does not. For general laws no feasible certificate was given; P116's matrix
  Bernstein is as vacuous as P93's.

## P99: slope from mean and noise response (lag-free SDE)

| claim | label | verdict | evidence |
|---|---|---|---|
| Thm 1, (7)–(9): OU optimum e^z + z − 1 = R, F₀'' > 0 | proved | CORRECT | Re-derived. |
| Cor 1: s_B = ½ at linear response | proved | CORRECT | — |
| Cor 2, (11)–(12): η* ~ log D / D | proved | CORRECT for fixed h; NOT the engine's family | Under force scaling H ∝ D^-½, R is constant along D and s_D = −½ exactly at linear response. |
| Lemmas 1–5, (13)–(20): heat identity, T₂ = 0, ν = j²/S, ΔP = 2‖y‖² | proved | CORRECT | Re-derived. T₂ = 0: E‖Φ(G+au)‖² − S = −0.00001 ± 0.0005 at a = 0.5 (rank one, 8×8), while ‖EΦ‖² = 0.018. The quartic term appears at a = 2. |
| Thm 2, (23); (25); (28)–(29) closed form | proved | CORRECT | (27) by quadrature equals (29) to 10⁻⁸ at three parameter sets (`p99_predict.out`). |
| (30): Δ_noise = (4 − z) tanh(z/2) / 4K | proved in model | CORRECT in its model; model WRONG for momentum | See W1. |
| Thm 4, (31)–(33): Δ₁ → 0 like κA / log K | proved in model | CORRECT; (31) holds at the three test points | — |
| (34) and "noise cannot give +0.07" | proved in model | Conclusion CORRECT (the noise term is +0.013 at most under long-run R); z₀ WRONG | With z₀ wrong, P99's literal prediction is 0.031–0.053, too small by up to 2×. |
| "persistent +0.07 is not a nonzero asymptotic offset" | heuristic | CORRECT (numerically confirmed) | K₀ = 32768 gives 0.049 ± 0.001 against 0.046 predicted with long-run R. The excess decays, slowly. |
| Thm 5, (35)–(39): c, v, ρ, κ, ν do not fix the diffusion | proved | CORRECT | Filters (1,1,0) and (4/3,1/3,1/3): c = v = 2, γ as stated, S_LR = 5/3 and 1.6437. |
| (40)–(42): sign-map noise curvature; Hermite long-run covariance | proved | CORRECT | (40) against bivariate-normal quadrature at r = 0.2, 0.5, 0.9, agreeing to 10⁻⁴. |
| Lemma 6, Thms 6–7 | proved | CORRECT as far as checked; VACUOUS | At the operating point H* = 8 exp(3zM*√(2/π)/j + …) ≈ e⁹⁰. |
| §9A: E κ(U) = 1/(2(d+2)) | proved | CORRECT | Agrees with P102 (17). |

**W1 (the input to (29)).** R = 4j²AK/S uses the one-step update variance S. Under a momentum filter the diffusion is
the long-run sum Γ = Σ_q A_q C_q (P116 (40)). Its first chaos carries A₁ = ρ² = 32.9 at β = 0.95. So the correct
R = 4j²AK/tr Γ is about ρ² smaller.

*Corrected statement:* use
S_LR ∈ [A₁ dj² + (S − dj²), A₁ dj² + A₃(S − dj²)], with A₃ = 1 + 2r₁³/(1 − β³). The momentum factor then cancels in R
(R ≈ 4 r₀² K · dj²/(dj² + (S − dj²)/ρ²)), and z₀ matches the surrogate's realised contraction to 2–6%. Everything else
in (29) stands. The fitted Δ over B ∈ {1, 2, 4} is the least-squares slope of log₂(1 + Δ₁(A₁)·B).

## P100: exact lag/startup slope

| claim | label | verdict | evidence |
|---|---|---|---|
| Prop 1, (3)–(5): exact moment recurrence | proved | CORRECT | Equal to P94's `linear_exact.py` (lr unit 8). All six supplied slopes reproduce: 0.6994735, 0.5172242, 0.4903039, 0.6984809, 0.5422503, 0.5089865. All 18 c* agree to 9 digits. |
| Prop 2: positive minimiser, interval (6) | proved | CORRECT | — |
| (8)–(16), table (30): H, L, γ, Ω, S, P | proved | CORRECT | Recomputed: 16.3077006738, 18.05, 18.55, 3.6746700652, 1.932370739, 35.699880161. Δ = L − H to 10⁻¹⁰. |
| (21) first-order column of §5 | numerical | CORRECT | All six values reproduce. Poor at K_min(1−β) = 1.6 (0.638 against 0.699). |
| Thm 3, (17)–(21): remainder | proved | CORRECT as stated, VACUOUS | Hypothesis (19) needs K_min ≥ 3.8·10²⁴ at β = 0.95. |
| Cor 4, (23)–(24): the C/(K_min(1−β)) bound is false | proved | CORRECT | N(s − ½) = −33, −59, −85, −112, −139, −178 at N = 2¹²…2²². Convergence to the limit −20.07 is extremely slow (−11.7 at 2²²). |
| Thm 5, (67)–(69): exact β = 0 counterexample | proved | CORRECT | The remainder bound holds at N = 64…4096; errors 1.1·10⁻⁴ … 3.3·10⁻⁷ against bounds 1.5·10⁻³ … 2.5·10⁻⁶. |
| (27)–(28): bound with M = K(hx₀/σ)² compact | proved | CORRECT | This is the usable form (below). |
| §8: algebraic certificate | proved | CORRECT; not needed | The engine already minimises the exact recursion. |

*Engine reading.* The obstruction to the requested bound is that M = K(hx₀/σ)² grows with duration at fixed h, x₀.
Along the engine's force-scaled family M is constant, so (28) gives |s − ½| ≤ C(M, β)/(N(1−β)) there. The engine
should keep computing slope_lin from the exact recursion (`linear_lag.slope_lin`) rather than a closed-form constant.

## P101: self-induced filtered SNR

| claim | label | verdict | evidence |
|---|---|---|---|
| (1): stability interval | proved | CORRECT | — |
| (8)–(10), (17), (19), (21)–(22): R, γ, Q, Corr closed forms | proved | CORRECT | Against an independent 4-state discrete Lyapunov solve: agreement to 10⁻⁸ at 18 (a, β) points. Monte Carlo agrees within noise. |
| (2) L_b = c/(2δ²N) = 329.04 at 0.95 | proved | CORRECT | R/a = 329.04 at a = 10⁻⁷. |
| (3) (κ+2)/(κ+1); (40) 2θ/(θ+2); Thm 3 | proved | CORRECT | Convergence seen at β = 0.99 … 0.9999. |
| (27)–(31), (33), (37), (41): explicit bounds | proved | CORRECT where tested | — |
| (46)–(53): cubic certificate, uniqueness for W ≤ ½ | proved | CORRECT | One crossing each for W = 0.1 and 0.2 on a 2·10⁴-point scan. |
| (54)–(55): non-monotone, three crossings | proved | CORRECT | Exact fractions match; signs − + − +. |
| (56)–(57): a₀.₁, a₀.₂ enclosures | proved | CORRECT | Endpoint signs verified in exact rationals. |
| (60)–(62): \|Corr\| ≤ b²/√N | proved | CORRECT | The worst ratio over a grid is 1.0000 (≤ 1, tight as a → ∞). |
| (63)–(67): conditional law; 1 − γ/R → 0.4791459484 | proved | CORRECT | — |
| (68): b = ½, a = 1 example | proved | CORRECT | R = 125/56. |
| (69), (70)–(74) | proved | CORRECT (re-derived; not run) | — |

*Engine reading.* With Muon's normalised step, the effective gain on the raw gradient is a_eff ∝ η/σ. Along
fixed_tokens at η ∝ √B this gives a_eff ∝ B, so R ∝ B along the path. At the harness optimum (K₀ = 512, B = 1,
a = 1.4·10⁻⁴) R = 0.047. At B = 4 it is 0.19. Since a_eff ∝ z₀/K, R falls like log K/K, so the self-induced part
cannot carry a duration-independent Δ.

The conditional signal coefficient 1 − γ/R → 0.48 (β = 0.95) is the size of the error in treating the filtered
gradient as cμ + √v G with deterministic μ.

## P102: cubic coefficient and the spectrum

| claim | label | verdict | evidence |
|---|---|---|---|
| (1)–(2), (8)–(12): k(u) = −1/(2(d+2)) + β_{m,n}(τ(u) − ν), τ = Σs⁴ | proved | CORRECT | 8×8, 4·10⁶ draws: β₈₈ = −0.0468076, α = 0.0044807. Against the definition's Hermite expectation (4·10⁶ draws): rank one −0.04225 ± 0.00006 against −0.04233; rank-2 −0.0193 ± 0.0005 against −0.0189; flat −0.0011 ± 0.0006 against −0.0014; harness offset −0.0084 ± 0.0005 against −0.0074. |
| §3.3: 8×8 rank one −0.0423, not −0.0391 | numerical | CORRECT | The prompt's −0.0391 is WRONG (see above). |
| (17): E_U k = −1/(2(d+2)) = −1/132; "−0.0082" is one direction | proved | CORRECT | — |
| (18)–(19): full-response norm needs Σs⁶ | proved | CORRECT | — |
| (20)–(28): sufficient windows | proved | CORRECT, loose | Rank one: a₁₀ = 1.70 measured (ρs = 0.213); cubic-only gives 1.54. Harness e: a₁₀ = 4.0 (ρs = 0.50); cubic-only 3.69. |
| (29)–(35): exact ₁F₁ response; d = 8 radius 1.51245 | proved | CORRECT (the vector case matches P94's refereed 1.512) | — |
| (38)–(46): large-d limits, c = −29998.137 | proved | CORRECT as limits; IRRELEVANT at shipped sizes | c confirmed in exact rationals. d·k_rank1 = −4.6, −27.6, −128.7 at 16², 64², 256², against the limit −29998.6. (51)–(57)'s constants are astronomically large. |
| §10: β_{12,n} > 0 needs n ≥ (1564³·11⁷⁸¹)² | proved | CORRECT, but the threshold is ~10¹⁶⁰⁰ too big | (60): xq′ − q = 2.8945 at 1/√12 (> 2.8 ✓). Also: β_{12,n} = −0.032, −0.0051, **+0.00078**, **+0.00108** at n = 12, 48, 192, 768: k_rank1 = +4.9·10⁻⁴ (12×192), +9.4·10⁻⁴ (12×768). |

*Engine reading.* The rank-one coefficient shrinks slowly with size: the rank-one window a₁₀ ≈ √(0.1/|k|) is
ρs = 0.21, 0.06 and 0.028 at 8², 64² and 256². The Gaussian-direction window stays ρs ≈ 0.45. Real mean gradients
are low-rank, so they go nonlinear at far smaller SNR than the isotropic test suggests. The coefficient's sign can
flip on tall shapes. The engine should compute κ(e) = −α − β_{m,n}τ(e) per layer shape from T₀, T₁: one spectral Monte
Carlo per shape, seconds.

## P116: the full rule

| claim | label | verdict | evidence |
|---|---|---|---|
| §1.1 (1)–(2): nondimensionalisation | proved | CORRECT | — |
| §1.2 (3)–(5): s_D = −1 + 1/log D | proved | CORRECT for fixed H; WRONG as a verdict on the engine (W2) | — |
| (6)–(9): Stein form; independent entries make J diagonal; K-FAC reduces to mn scalars | proved | CORRECT | — |
| (10): one cubic step positive for every independent-entry law | proved | CORRECT | The sign-average identity is exact by enumeration. On the 1001×1001 separable counterexample, j₀₀ = 0.273 ≥ bound 0.187. |
| (11): one quintic step, bound 309/1600 | proved | CORRECT | The quintic sign-average formula is exact and ≥ ¾x²A². On the same law j₀₀ = 0.579 ≥ 0.036; the fivefold map is −0.112 there. |
| §2.4 "unresolved" for fivefold | — | GAP (no K* given) | The separable profile of the 1001² counterexample is positive at 64² (j₀₀·rms = +2.55 ± 0.01, κ-side 2.4), so any K* is shape-dependent. Separately, the independent-entry (not separable) 64² cross law is negative at 100σ. |
| (12): spike law positive | proved | CORRECT | 2×2, 4×4 and 8×8 at τ²/δ = 10, 10³, 10⁶: every j_ij > 0. The bound is 10⁻²–10⁻⁷ times the true value. |
| equal-spectrum pair (Σ_bad, Σ_good) | proved "using your enclosure" | WRONG as stated; conclusion CORRECT | The stated Σ_bad = ½vec(I)vec(I)ᵀ + δI is positive (eigenvalues 1.08–3.68, two estimators). Corrected pair at κ = 1000, spectrum {½+δ, ½+δ, δ, δ}: traceless-symmetric plane −0.145 (signature 2,2) against row-one plane +0.617. |
| (13)–(14): L = 7776, H₂ | proved | CORRECT, loose | P91 referee: the true sup is 484.9. |
| (15)–(18): log divergence near bad rays; universal positivity ⇔ pointwise monotone | proved | CORRECT | Consistent with the P92 referee's log-slope check. |
| (19)–(20) | proved | CORRECT; (20) VACUOUS | Its constant is 1.9·10⁹√δ. |
| §3.5: both signs on open sets of rank-k F | proved | CORRECT; GAP on the asked Gaussian-F threshold | No ensemble theorem given. |
| (21)–(22): quaternion | proved | CORRECT | q(½) = 0.765439, q′(½) = −5.437567, q″(½) = 221.28; J_⊥ = −2.316; j_⊥′(0) = −38.77. |
| (23): Hurwitz–Radon; e* > 10⁻⁹ | proved | CORRECT; GAP | Known: ε* > 110 (P92 referee). No sharp ε₀* and no sign pattern given. |
| §4.1–4.3 (25)–(27): matrix Bernstein + Lanczos certificate | proved | CORRECT, VACUOUS | M₀·rms = 7776·rms/r₀ ≥ 1.5·10⁴ at r₀ = rms/2. The radius exceeds the operator's whole spectrum at any N ≲ 10⁸. |
| §4.4 (28): per-entry K-FAC certificate | proved | CORRECT and FEASIBLE; the refutation side is weak | See the check below. |
| (29): Ŝ, T̂ variances | proved | CORRECT | The U-statistic variance was re-derived: ζ₁ = 2U, ζ₂ = 2T² + 6U. |
| (30)–(34): Hermite expansion, cubic purity form | proved | CORRECT (= P102) | — |
| (35)–(36): tr T₂ = 0 | proved | CORRECT | See P99. |
| (37)–(43): Hermite filter multipliers | proved | CORRECT | Direct lag sums: A₁, A₃, A₅ = 32.90445, 8.11555, 3.85402 (0.95); 1.71429, 1.01302, 1.00037 (0.5). r_ℓ = r₁β^{ℓ−1}. |
| (44)–(46) | proved | CORRECT | — |
| (47)–(48): mean lag expansion | proved | CORRECT | 27/27 (β, z, K) points inside the remainder bound. |
| (49)–(54): self-induced split | proved | CORRECT (= P101) | — |
| (55)–(57), §8.1, (58)–(60) | proved | CORRECT (re-derived; (56) not run) | — |
| (61)–(65): diffusion budget, clocks | proved | CORRECT | — |
| (66)–(67): token-clock momentum makes η ∝ B | proved (frozen noise) | CORRECT in the linear regime | The momentum is absorbed in ηρ, with ρ² ≈ 2/(1−β). |
| (68)–(69): HyperP vector step | proved | CORRECT | −1/20 at d = 8. |
| §8.3: "not proved that they sum to +0.07"; the K → ∞ limit undecided | — | GAP, now closed numerically | The corrected P99 (29) predicts the size, the β-dependence, the fixed_batch sign and the decay (summary table). |

**W2 (P116 §1.2, the headline correction).** P116 shows that for fixed H the terminal-loss optimum has η* ~ √B log D/D,
and concludes that no B^{½+Δ}D^{−½−Δ} law is determined.

The engine's batch/duration rule is stated along an iso-horizon family whose mean force scales as D^-½: this is the
`TrainingScale` mean monomial, and the harness's `scaling="force"`. In that family, P116's own (1), together with the
SDE limit, gives the structure.

*Corrected statement.* Take the SDE limit at fixed β, ε co-scaled with σ√v/√B, and H ∝ D^-½. The loss depends on
(z = ηHK-type contraction, a = H y₀ ∝ √(B/D), K a² = const). Hence η* = √(B/D)·G(B/D) exactly. The exponent
corrections on B and D are opposite, and both are d log G/d log(B/D), which vanishes as the initial filtered SNR goes
to 0.

Lag and startup break this at O(log(K)/(K(1−β))) (P100).

*Test (shipped EngineOptimizer, fixed_batch, K₀ = 2048, 3 seeds).* The structure predicts Δ along D with the opposite
sign and smaller magnitude, since A falls as 1/D across the path. Predicted −0.020 / −0.001 at β = 0.95 / 0.5;
measured Δ_NL = **−0.019 ± 0.004** / **0.000 ± 0.005**.

**Scalable check (P116 (28), implemented: `kfac_cert.py`).** The Stein score of every entry comes from one map
evaluation per draw. Results at α = 0.05, union over the d entries, T = 6:

| law | N | margin min j·rms | P116 radius | variance-adaptive (EB) radius | P116 | EB |
|---|---|---|---|---|---|---|
| 64² isotropic | 10³ / 10⁴ / 10⁵ | +4.75 / +5.39 / +5.58 | 19.4 / 4.5 / 1.27 | 27.4 / 3.0 / 0.40 | –/✔/✔ | –/✔/✔ |
| 64² cross (j₀₀ < 0) | 10³ / 10⁴ / 10⁵ | −1.23 / −1.18 / −1.16 | 30.4 / 7.1 / 1.99 | 41.4 / 4.3 / 0.47 | –/–/– | –/–/**refuted** |
| 256² isotropic | 10³ | +9.58 | 89.9 | 131.6 | – | – |
| 256² cross | 10³ | −1.88 (single noisy Stein estimate) | 35.1 | 50.6 | – | – |

At 256² only N = 10³ was run (the 4·10³ run was cut for time). The cross law reads negative there too, but only as a
noisy estimate; the 64² value is the established one (central differences, 100σ). The margin and the radius both scale
like √d, so the N needed is nearly size-independent: about 10⁴ to certify an
isotropic-like law. At 1000×1000 that is about 10⁴ quintic evaluations, about 1 h on CPU.

This covers only laws known to be independent-entry or exactly K-FAC. Estimating the Kronecker factors adds an error
term that the certificate does not carry yet.

## The rule #249 should ship

1. **Exponents.** lr ∝ B^{½+Δ} D^{−½−Δ} along the declared iso-horizon family (mean force ∝ D^-½), at fixed β (Muon's
   fixed memory class) and ε ∝ σ√v/√B.
   - Δ = d log G/d log(B/D) is one function of B/D (W2): η* = √(B/D)·G(B/D).
   - Ship Δ = 0 with the stated regime below. Report the first-order Δ as a derived correction, not a fitted one.
   - Adam-ε clock: ε tracks the gradient RMS, so ε ∝ B^{-½} (P116 (65); inside a square root, B^{-1}).
   - β clock: fixed. A token-clock β (1−β ∝ B) changes the lr rule to η ∝ B at fixed D (P116 (67)), so the engine must
     not combine the two.
2. **The derived correction (first order, P99 (29) with long-run R):**
   - Δ₁ = A·[κ(e)·R E(1−2E)/(z₀(1+E)) − H(z₀)/(2dRz₀(1+E)) + ν(4−z₀)tanh(z₀/2)/R], with E = e^{−z₀}.
   - A = ρ²‖H x₀‖²/σ² is the filtered initial SNR² (Frobenius, per-sample σ), and ρ² = c²/v.
   - κ(e) = −α_{m,n} − β_{m,n}τ(e), with e the mean gradient's direction and τ = Σs⁴.
   - ν = j²/S.
   - z₀ is the exact linear surrogate's realised contraction, −2 log(E x_K/x₀), which `linear_lag` can already return.
     It replaces the e^z + z − 1 = R root and so absorbs the long-run covariance.
   - Leading term: Δ₁ ≈ κ(e)A/z₀.
   - The fitted exponent over B ∈ {1, 2, 4} is the slope of log₂(1 + Δ₁·B).
   - Against the shipped optimizer: 0.075 / 0.046 predicted vs 0.070 ± 0.003 / 0.049 ± 0.001 measured at K₀ = 2048 /
     32768. It overshoots by 40% at 512, where κ·A·B ≈ 0.6, and is −0.020 vs −0.019 ± 0.004 along fixed_batch.
   - Ship it as the derived first-order correction, valid while κ(e)·A_max ≲ 0.3; beyond that, as an upper estimate.
3. **Checkable conditions (each a number the engine computes):**
   - (a) Lag/startup: |slope_lin − ½| ≤ θ from the exact recursion. This exists.
   - (b) Initial-SNR nonlinearity: |κ(e)|·A_max/z₀ ≤ θ, at the largest B/D in range.
   - (c) Self-induced SNR: R(a_eff, β) from P101's closed form at a_eff = η_eff·h ≤ W (exact, O(1)). This is a
     diagnostic, since it decays like log K/K.
   - (d) Susceptibility positive at the executed ε (below).
   - (e) β fixed and ε co-scaled.

   Fail (b) or (d), and the rule is reported as "√(B/D) × derived correction" or "premise unverified" respectively,
   never silently.
4. **What `mean_susceptibility` should compute, and at what cost:**
   - **Keep the numerical Lanczos reading** on E DΦ_ε under the estimated law: about 37 CPU-min per 1000² shape. No
     feasible general certificate exists (P93; P116 (25)–(27) vacuous).
   - **Add the per-entry fast path** when the law is declared or estimated independent-entry/K-FAC.
     - Rotate to the factors' eigenbases and estimate all mn diagonal j_ij by the truncated Stein score with an
       empirical-Bernstein radius.
     - It certifies at N ≈ 10⁴ (64²) and refutes the 64² cross law at N = 10⁵.
     - Cost: N quintic evaluations, no Lanczos.
     - Because K-FAC laws can be negative (cross law at 64²; separable at 1001²), this path is a check, never an
       assumption.
   - **Report κ(e)·d and the window ρs₁₀ ≈ √(0.1/|κ(e)|)/√d** per shape for the mean gradient's direction. This drives
     condition (b). Rank-one mean gradients at 256² go nonlinear at ρs ≈ 0.03.
   - Drop "Σ_δ = ½vec(I)vec(I)ᵀ + δI" from any premise text that cites it. Use the traceless-symmetric plane.

## Lean candidates tied to the engine

1. **`nesterov_hermite_multiplier`**: r_ℓ = r₁β^{ℓ−1}, A₁ = c²/v and A_q = 1 + 2r₁^q/(1−β^q), in exact rationals.
   - Verifies the long-run covariance the corrected R uses (`linear_filter.Filter.power_sum`, `sde`).
2. **`ou_optimum_unique`**: P99 Thm 1. e^z + z − 1 = R has one root, with F₀'' = (1 + e^{−z})/R there, plus the β = 0
   exact optimum P100 Thm 5.
   - Backs `linear_lag`'s optimum search and the log D/D statement.
3. **`self_induced_snr_closed_form`**: P101 (8), (17), (19) as polynomial identities with the Lyapunov equation, and
   (60).
   - Ties to `linear_lag.SnrPath`'s fluctuation part.
4. **`zero_homogeneous_noise_flat`**: P99 Lemmas 2–3. ΔM + y·∇M = 0, T₂ = 0, ν = j²/S.
   - Fixes ν in the correction from j and S.
5. **`equivariant_cubic_affine_in_purity`**: P102 (8)–(12) (two-coefficient form, Laplacian equation, Gram
   determinant (m−1)(n−1)(m+2)(n+2)).
   - Behind the engine's κ(e) per shape.
6. **`one_step_independent_entry_positive`**: P116 (10)–(11) sign-average identities.
   - Lets the premise text state precisely that one NS step is positive for K-FAC laws while five are not.

## Open gaps (givens for the next round)

- **Second order in A.** First order overshoots at K₀ = 512 (0.100 against 0.072 ± 0.009), where κ·A·B ≈ 0.6.
  Wanted: the A² term of z*(A), and the momentum lag's effect on A (the filtered mean leads μ_t by τ = β²/(1−β)).
  Givens: the data in the summary table, and +0.010 ± 0.003 at β = 0.5 against +0.004 predicted.
- **Fivefold K-FAC threshold.** No answer gives K*. Givens: the separable counterexample needs size (negative at
  1001², κ = 37.6 per side; the same profile is positive at 64²); independent-entry laws are already negative at 64².
  Wanted: a sufficient condition on the separable variance profile and shape, given h(u) = √u q(√u) has 10 decreasing
  intervals in t ∈ (0, 1].
  Given: the cross law (row arm 0.2, column arm 0.27, corner 10⁻⁴, bulk 0.53) has j₀₀·rms = −1.20 at 64².
- **Gaussian-F rank threshold** (k = 2 indefinite, k ≥ 4 positive in 154/154 draws) and the **sharp universal ε₀***
  (known > 110, ≤ 301): unanswered in this round.
- **Cubic sign on tall shapes.** β_{12,n} changes sign between n = 48 and 192. Wanted: the crossover n*(m), and whether
  the engine's shapes cross it.
- **Certificate with estimated factors.** The K-FAC per-entry check needs a bound for the error in estimating A, C from
  N gradients.
