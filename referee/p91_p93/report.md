# P91–P93 referee report: Newton–Schulz mean susceptibility

Scripts and raw logs: branch `cl-referee-p91-p93`, `referee/p91_p93/` (numpy/scipy float64, exact `Fraction` where an
answer claims exact rationals; the executed quintic (3.4445, −4.7750, 2.0315), K = 5). Units: j·rms, rms = √tr Σ,
ε₀ = ε/rms, unless stated.

**Summary.**
- **P91 settles target 1 in the negative, and it is right.** Independent-entry positivity is false: the 513×513 array (32)
  has j₁₁ = −0.00231 ± 0.00012 (Monte Carlo of the executed map, 19σ), against a prediction of −0.00236. The
  exact-integer certificate runs verbatim in 13 s. Separable (two-sided Kronecker) positivity is also false: the limit
  j_∞ = −0.0855 checks, and the referee found a separable counterexample at engine size: a 1001×1001 array V = a cᵀ with condition number 37.6 on each side has j₀₀ = −0.112 ± 0.019 (two runs, N = 800, 5.9σ), against a d → ∞ limit of −0.152. The mechanism is new: concentrated "cross-star" arms put
  both normalised singular values where h(u) = √u q(√u) decreases. h′ < 0 on 11 intervals of t ∈ (0, 1], the first
  being [0.00621, 0.00801].
- **P92 is correct where it claims proof. It refutes the k₀/k₁ question only in the open-set sense.** Referee numerics
  answer it for the Gaussian ensemble, across five shapes:
  - k = 2: indefinite in 34/34 draws;
  - k = 3: mixed, 13/34 draws indefinite;
  - k ≥ 4: positive in every draw (0/154 indefinite).

  The ray-average limit holds, but the full-rank law reaches it only when the floor is ≲ 10⁻⁴ of the signal rms.
  Hurwitz–Radon constants, the 845/846 crossing and the damping enclosures all check.
- **P93's certificate is sound but never fires at a feasible budget.** At 64×64 and N = 1000, the certified error is
  δ·rms = 240–500, against margins of 0.7–10. A positive case needs N ≈ 6·10⁷ samples (v_det), or 4.6·10⁶ even with an
  oracle variance. Its 1000×1000 cost figure (1.8·10¹⁵ flops, N = 1000, t = 200) is arithmetic for a budget that
  certifies nothing.

## P91 — independent-entry and Kronecker positivity

| claim | label | verdict | evidence |
|---|---|---|---|
| (1)–(7): p([0,5/4]) ⊂ [0,5/4]; sup\|q′\|, \|q″\|, \|q‴\| ≤ 7776, 8.9·10⁷, 8.0·10¹¹; L = 51⁵; C = 177391296 | proved | CORRECT (loose) | Grids: max p = 1.2024. True suprema are 484.9, 1.6·10⁵ and 8.7·10⁷. 25920459/512000 < 51 is exact. |
| (8)–(10): score identity, J diagonal; scalar exception at m = n = 1, ε = 0 | proved | CORRECT | Re-derived. |
| (15)–(17): the 2×2 reduction Q(H_d/r)₀₀ = Ψ(X) | proved | CORRECT | Matches the executed iteration to 10⁻¹⁰ at x ∈ {−0.03, 0, 0.02}. |
| (18): q + tq′ < −1/20 on [0.00688, 0.00726], with its interval table | proved | CORRECT | The maximum on a 4·10⁵ grid is −0.160. The exact endpoint images lie inside the table. |
| (19)–(23): j_∞ < −1/64 at κ = 1/20000 | proved | CORRECT | Quadrature gives j_∞ = −0.08549. 5003·48 < 2²⁵. |
| (24)–(31): finite-d error < 1/1024 at d = 10⁶⁴, so −250 < j₀₀ < −1/100 | proved | CORRECT | Steps re-derived: Δ_d is independent of X; E‖B‖_op is bounded via tr(ZZᵀ)². The bound L·√(2/πκ)·10d^{−1/4} ≈ 3.9·10⁻⁵ is within the claimed 2·10⁻⁴. A direct simulation is infeasible at d = 10⁶⁴; the referee's d = 1000 version (below) is negative at 5.9σ. |
| (34): missing-corner derivative (A q(A/R) − B q(B/R))/(A² − B²) | proved | CORRECT | Finite differences of the executed map agree to 10⁻⁸ for arm lengths 3, 6 and 20. |
| (35)–(41): T ~ Beta(256,256), R² ~ χ²₁₀₂₄; certificate −0.075529 < E F(T) < −0.075528 | proved (exact integers) | CORRECT | The verbatim script's asserts hold, giving floor(10¹²·E F) = −75528783639 (`cert_p91.log`, 13 s). Quadrature gives −0.0755287836. E 1/R = 0.031273 ∈ [1/32, 1/√1022]. |
| (32)–(33), (42): 513×513 array, −0.003 < j₁₁ < −0.002 | proved | CORRECT | Monte Carlo of the executed map gives −0.002314 ± 0.000121 (N = 1000, `p91_c.log`). Cδ√262145/1022 = 8.9·10⁻⁵ < 1/5000. |
| §4.1 (43)–(46): universal positivity ⇒ h monotone on u + v ≤ 1 | proved | GAP (minor) | The "disjoint row of d entries" must use fresh rows **and** columns. A row sharing the arm's columns couples to it and changes the singular structure. With fresh rows and columns, the block-diagonal Φ makes the proof go through. |
| (47): −0.156672 < h′(1/2) < −0.156670 | proved | CORRECT | Exact rationals via (6.10) and the integer recurrence: −0.1566711. |
| §5 (48)–(50): counterexamples at every fixed absolute ε | proved | CORRECT, scope | It works by rescaling the variances, c ≥ 4·10⁶Lε. It says nothing about fixed relative damping ε₀. At the engine's ε₀ ~ 10⁻⁷ the sign is unaffected in practice, since t moves by a factor of 10⁻⁷, but no bound is given. |
| (51)–(53): weighted row, column and total positivity; c₀/(η + √3) | proved | CORRECT | Re-derived; E R⁴ = S² + 2ΣV². |
| (54)–(55): one-sided Kronecker and iid bounds | proved | CORRECT | Same as P82 (2.2), where Monte Carlo was tight within 1.1–1.3×. |
| (56)–(58): η ≥ 10⁵ ⇒ positive for any V | proved | CORRECT, vacuous | P92 (9.8) gives ε₀ ≥ 301 for any law. |
| "no uniform lower bound; the support-limit route fails" | proved | CORRECT | Follows from the above. The P82 numerics missed it because 2×2 and 3×3 patterns do not concentrate T. |

**Failing step and correction (GAP).** §4.1: the padding block must occupy rows and columns that are disjoint from both arms. Corrected statement: for u, v > 0 with u + v ≤ 1, there is an independent-entry array of size (d+2)×(2d+1) whose j₁₁ tends to (h(u) − h(v))/(u − v).

**Referee additions.**
- h′(u) < 0, that is q(t) + tq′(t) < 0, on 11 disjoint t-intervals in (0, 1]. They start at 0.00621, 0.0157, 0.0368 and 0.0739, and include t = 1/√2.
- The separable limit j_∞(κ), with arms of total 1, is negative on three windows of κ ∈ [10⁻³, 10³] (241-point grid): 1/κ ∈ [500, 714], [119, 179] and [22.4, 28.2]. The last is the most negative at κ ≥ 0.01: −0.152 at 1/κ = 26.6. It is also negative at P91's 1/κ = 20000.
- **A finite-size separable counterexample** (`check_p91_separable.py`, `p91_sep*.log`). P91's family (12) with κ = 0.0376 and d = 1000: a_0 = κ, a_i = 1/d; c_0 = 1, c_j = 1/(κd). Row and column condition numbers are 37.6. Pathwise Monte Carlo of the executed map gives j₀₀ = −0.154 ± 0.036 (N = 200) and −0.097 ± 0.022 (N = 600, independent seed); combined −0.112 ± 0.019, √S·j₀₀ ≈ −0.6. Equivalently, Σ = A ⊗ C with diagonal A, C of condition number 37.6 each: the K-FAC form, at moderate conditioning.

## P92 — near-low-rank laws and damping

| claim | label | verdict | evidence |
|---|---|---|---|
| (2.1)–(2.4): score identity, positive weighted trace, angular formula | proved | CORRECT | Re-derived. |
| (3.1)–(3.2): k ≥ 2 limit e_{k,1}E_w DΦ₀(Fw), full operator | proved | CORRECT | The distance ‖J_δ − J₀‖ falls with the floor's share of the signal rms (`p92_rate.log`). At 4×4, k = 2: 6.4, 1.2, 0.16, 0.10 at floor rms/signal rms 10⁻², 10⁻³, 10⁻⁴, 10⁻⁶ (MC se 0.04). At 4×4, k = 3, and 3×5, k = 3, it is at the noise level by 10⁻³. |
| (3.3)–(3.5): rates O(√δ), O(δ log), O(δ) | proved | CORRECT, vacuous constants | M = 5.4·10¹⁰. In practice the limit is reached only once √(floor) ≪ t* = 0.0041 relative to the signal. |
| (4.1)–(4.3): rank-one log with cutoff √δ + ε; (4.2) slope | proved | CORRECT | The log slope over δ ∈ [10⁻¹⁶, 10⁻⁸] matches φ₀·PDΦ₀(Â)P to relative error 3–4·10⁻⁴ (z by quadrature, `p92_rank1.log`). |
| (4.8): generic rank-one sym DΦ₀(Â) indefinite, λ_min ≤ −c²/5A | proved | CORRECT (weak) | Holds in 15/15 draws at 2×2, 3×3 and 4×6. Actual λ_min is −2.6 to −8.2, against bounds of order 10⁻⁵. |
| §5: both signs on open sets for every k ≥ 2 | proved | CORRECT | Construction re-derived. P93 Thm 15 is the same family; at 64×64, k = 31, it reads 0.682 against the bound 0.665. |
| target 2: k₀(m,n), k₁(m,n) for generic F | — | GAP | Answered only in the open-set sense; the answer concedes the ensemble question. Referee numerics for iid N(0,1) F (`p92_rank_*.log`), with 5–8 draws per cell, split halves, at 4×4, 8×8, 6×10, 16×16 and 4×32: k = 2 indefinite in 34/34; k = 3 in 13/34; k = 4, 6, 8, 16, 31 in 0/154, all with clear margins (λ_min·rms ≥ +0.17). So empirically k₀ = 2 and k₁ = 4 at every tested shape. |
| (6.1)–(6.7): HR transverse spectrum e_{k,1}[(r/k)α_h + (1 − r/k)β_h]; complete share (h+2)/2h | proved | CORRECT | (6.1) and (6.6) checked on explicit complex, quaternion and octonion matrices; the octonion uses P92's Cayley–Dickson formula. Ray averages of the executed map (`p92_hr.log`): complex k = 2 gives {−6.81, −2.45, 1.92}, against predicted {−6.815, −2.448, 1.919}. Quaternion transverse eigenvalues lie in [−2.330, −2.305], against −2.3158. Octonion mean −0.063, against −0.0629. Longitudinal values match (6.3). |
| table α_h, β_h (h = 2, 4, 8); c₄, c₈ enclosures; q′(√3/2) | proved | CORRECT | Exact `Fraction` arithmetic: every enclosure holds. |
| (6.11): anisotropic HR shares | proved | UNVERIFIED | Derivation plausible; not run. |
| (6.12)–(6.13): damped HR | proved | CORRECT | Quaternion, ε₀ = 0.05: formula −2.4827, MC [−2.491, −2.472]. At ε₀ = 0.3: formula +0.6211, MC [+0.621, +0.631]. |
| (7.2)–(7.5): 2×2 eigenvalues j_S, j_T; j_S > 0 always | proved | CORRECT | The pairing proof was re-derived. Quadrature matches Stein MC at 4 points to ≤ 2σ. min j_S over a 21×21 (κ ∈ [1, 10⁴], ε₀ ∈ {0} ∪ [0.01, 400]) grid is +6.8·10⁻³ > 0. |
| (7.6): scalar integral; (7.9) ∫f₈₄₅ ∈ [0.0022107, 0.0022322], ∫f₈₄₆ ∈ [−0.0016449, −0.0016235] | proved | CORRECT | The adaptive 1-D quadrature gives +0.0022214305 and −0.0016341827. The crossing is at κ* = 845.5762. A 2-D grid needs 800 θ-panels to agree. |
| (7.7)–(7.8): degree-3131 polynomial N(√κ) classification | proved | UNVERIFIED | Not implemented. Its root 845.576 is consistent with the quadrature. |
| ε₀ = 0.5 crossing ≈ 19.65 | numerical | CORRECT | 19.653. |
| "characterise the set of (κ, ε₀) where J ≻ 0" | — | GAP (reduced to one scalar integral only) | Referee sign map of j_T (`p92_damp.log`; coarse grid, error ~3·10⁻⁵ near ε₀ = 0):
  - J ≻ 0 for every ε₀ on the grid when κ ≤ 15.8.
  - The indefinite set has three components: ε₀ ≈ 0.28–0.5 from κ ≈ 20 upward; ε₀ ≈ 4.6–14 from κ ≈ 160 upward; and ε₀ = 0 to 0.0175 from κ = 845.6 upward.
  - The rank-2 limit (κ → ∞) adds (48.3, 66.7), which lies between grid columns.
  - The boundary is not monotone in either variable. |
| (8.1)–(8.2): Λ(ε₀) negative at 1/2, 50, 60 and positive at 1, with stated enclosures | proved | CORRECT | Quadrature: Λ(½) = −0.7710077875, Λ(1) = +0.4649348345, Λ(50) = −0.0068735732, Λ(60) = −0.0138019480, each inside its enclosure. On (0, 1000] Λ changes sign 7 times: at 0.011, 0.209, 0.711, 2.357, 10.72, 48.29 and 66.71. It is negative first and positive beyond 66.71, so for this law the sign settles only at ε₀ ≈ 66.7. |
| ε*_{m,n} > 60 (8.4); > 110 with dimensions unrestricted (§13.2) | proved | CORRECT | g₁₁₀(1) = −0.038440 exactly, inside (−0.039, −0.038). Λ(60) < 0 as above. |
| (9.1)–(9.8): \|q′ − A\| ≤ AK₀t², universal ε₀ ≥ 301, any centred law | proved | CORRECT | K₀ exact. max (A − q′)/(At²) = 89994.4 = K₀ is attained as t → 0, so the constant is sharp. 301⁴ − 90000·302² = 181201. |
| (9.9): 0.00411135155 < t* < …156 | proved | CORRECT | Exact sign change of q′ across the endpoints. |
| §11: quaternion polynomials Q_S, Q_T; κ = 10¹² rigorously indefinite | proved | UNVERIFIED (Q_S, Q_T); CORRECT (10¹² case) | The leading coefficient is consistent: 7C₁₆·[x¹⁵⁶⁹]Q_T = √(2π)/16·(3q′ + 2q) = −2.3158·… In P92's convention the referee's crossing is at κ ≈ 63: λ_T(60) = +0.0025 ± 4·10⁻⁵ and λ_T(80) = −0.0148 (Stein, 4·10⁶ draws). |
| §12: no finite-sample classifier; robustness (12.1)–(12.3) | proved | CORRECT (12.1); UNVERIFIED and vacuous (12.2)–(12.3) | At ε₀ = 10⁻⁷, R(T, η) carries L/ε₀² ~ 10²¹. |
| §13.1: vectors positive at every ε | proved | CORRECT | — |

**GAP (target 2), corrected statement.** "For every k ≥ 2, both signs occur on nonempty open sets of F (P92 §5). For F with iid N(0,1) entries, at 4×4 … 16×16 and 4×32, the low-rank limit is indefinite in every draw at k = 2, mixed at k = 3 (≈ 40%), and positive in every draw at k ≥ 4: numerical." Structured exceptions exist at k = 4 (quaternion) and k = 8 (octonion), so the ensemble threshold is not a rank theorem.

## P93 — a certificate computable at scale

| claim | label | verdict | evidence |
|---|---|---|---|
| Thm 1–2: H_ε = (T − ½(v⊗u + u⊗v))/s; one-SVD formula (2); product of divided differences (3) | proved | CORRECT | The matrix-free operator matches finite differences of the executed map to ≤ 10⁻⁹ at 5×3, 3×5, 6×6 (ε = 0, 0.7) and 4×7 (`p93_ops.log`). |
| table (4): single-sample spectrum | proved | CORRECT | Matches dense eigenvalues to 10⁻¹⁴, square and rectangular. |
| Lemma 3–4 constants (L = 1024, …) | proved | CORRECT (loose, 2× on L) | Grids. |
| Lemma 5, Thm 6, (13)–(14) | proved | CORRECT | Agrees with P92 §3 and the referee's limit numerics. |
| (16)–(17): ray estimator, B_ray = Lc_{k,1}/σ | proved | CORRECT | Observed max‖Y‖·rms is 497–859, against B_ray·rms = 1050–1810. |
| (19), §4.1: radial quadrature, 1564-node exactness | proved | CORRECT (derivation) | Not exercised. |
| Thm 7–9, (27)–(32): cutoff, covariance and damping bias | proved | CORRECT, vacuous | C₃ = 1.76·10¹⁰ and C_ε = 4.8·10⁶. At ε₀ = 10⁻⁷ none are useful. |
| Thm 10–11, (38): matrix Bernstein; pilot variance | proved | CORRECT | Standard. In implementation (37) is *worse* than v_det at 40 pilots: the b_v term dominates. |
| Thm 12, (42): Schur certificate | proved | CORRECT | Re-derived. |
| Thm 13, (44)–(51): randomized Lanczos lower bound | proved | CORRECT | Table 109/357/1176 reproduced exactly. |
| Thm 14: rank-2 J H₋ = q′(1/2)√(π/2)H₋, J H₊ = 2q(1/2)√(π/2)H₊ | proved | CORRECT | Embedded at 64×64 the Lanczos estimate is −9.638·(1/rms) = −6.815 at σ = 1, exactly as predicted. Complex spectrum at 4×4 as above. |
| Thm 15, (56): positive row family | proved | CORRECT | 0.682 against the bound 0.665 (rms units, k = 31). |
| §9.3: rank-31 indefinite at any ε > 0 | proved | CORRECT, but effective rank 2 | The 29 extra directions have amplitude 10⁻¹⁰. It is not evidence about rank-31 laws with a spread spectrum. |
| Thm 17 (61) | proved | CORRECT | Positive only for ε₀ ≳ H₂/a⁵ ≈ 10⁴, weaker than P92's 301. |
| "computable with O(k) SVDs …; N = 1000, t = 200 at 1000×1000 costs 1.848·10¹⁵ flops" | proved arithmetic | WRONG as a certificate budget; GAP for the ask | Run end to end at 64×64 with N = 1000 (`p93_cert64.log`): every case is INCONCLUSIVE. δ·rms = 262, 240, 415 and 294; the margins are +3.98, +0.68, −9.64 and −4.83. N needed for ρ ≤ margin/2: 6.0·10⁷ (Gaussian k = 31, v_det), 8.0·10⁷ (pilot), 4.6·10⁶ (oracle variance); 1.7·10⁹ for the row family. Lanczos steps (44): 625–1630, not 200, each costing N applications. The negative witness never fires on the counterexamples (+490, +348). At 256×256 (`p93_cert256_*.log`) all cases are again INCONCLUSIVE:
  - Gaussian k = 31, N = 150: estimate +6.73, δ·rms = 857, N needed 2.1·10⁷ (v_det) or 2.0·10⁶ (oracle), 695 Lanczos steps.
  - rank-2, N = 100: estimate −9.638, δ·rms = 1890; the witness does not fire.
  - quaternion, N = 100: estimate −5.04, δ·rms = 1340; the witness does not fire.
  At 1000×1000 (`p93_cost.log`, 4 cores, contended): one SVD with its tables takes 8.1 s and one application 0.29 s (≈ 28 GFLOP/s). The answer's own N = 1000, t = 200 is 7.5·10⁴ s, about 21 h. A budget that would certify (N ~ 10⁷, t ~ 700) is ~10⁹ s. |

**Failing step and correction.**
- **The step that fails:** "N = 1000, t = 200" and "it retains the averaging, so it is not vacuous". It stays vacuous because the range and variance enter at the worst-case scale L·c_{k,1}/σ ≈ 10³/rms. The averaging keeps the *mean* positive; the Bernstein radius ρ still sees the per-sample spread, which q′(0) = 485 on near-null singular modes drives.
- **Correct statement:** the Schur certificate is valid with failure probability η_v + η_m + η_L. At m = n = 64 it needs N ≳ 10⁷ samples and t ≳ 600 Lanczos steps, each step costing N operator applications, for a margin of ~1/rms. That is ≳ 10¹⁰ applications of cost 8n³, so it is infeasible at 1000×1000. The prompt's ask, a certificate computable at scale, is therefore open.

## Consequences for #249

1. **The Kronecker premise is false, not merely unproved.** Both independent-entry and two-sided Kronecker laws can have j < 0.
   - Rigorous instances: P91's 513×513 array and its separable array.
   - By bi-orthogonal equivariance, Σ = A ⊗ C reduces to V = a cᵀ, so the K-FAC form E[δδᵀ] ⊗ E[xxᵀ] is covered by the separable counterexample, and at moderate conditioning: 37.6 per side at 1001×1001 gives j₀₀ = −0.112 ± 0.019.
   - Remove "Kronecker ⇒ J ≻ 0" from `QUINTIC_MONOTONICITY`.
   - Derivable rules: vectors, any Σ and any ε (P92 §13.1, P82 (2.1)); one-sided Kronecker, any ε (P91 (54)); iid (55); ε₀ ≥ 301 for any law (P92 (9.8)), irrelevant at ε₀ ~ 10⁻⁷.
   - Everything else is a stated premise that must be checked per layer.
2. **Effective rank is not a safe proxy.**
   - Generic Gaussian factors flip sign between k = 2 (always indefinite) and k = 4 (always positive), with k = 3 a coin flip.
   - Structured laws break this: quaternion k = 4 and octonion k = 8 are negative.
   - The 513×513 counterexample has participation ratio ≈ 10³.
   - Report the participation ratio as a risk flag only.
3. **What `mean_susceptibility` should compute.**
   - **Estimand.** J = E DΦ_ε(G) under the fitted law FFᵀ + λP, at the *executed* ε (the filter's ε/√v).
   - **Low-rank part.** Use the one-SVD operator (P93 Thm 2, verified here) and the ray estimator: radial factor e_{k,1} at ε = 0, or a radial quadrature at ε > 0. Pathwise DΦ has infinite variance at k = 2, ε = 0.
   - **Ray average alone only near rank deficiency.** Use it only when the floor is ≲ 10⁻⁴ of the signal rms (k = 2); otherwise sample the full covariance. At a floor of 10⁻² the ray limit was off by 6.4 in rms units.
   - **Spectrum.** Lanczos (~60–120 steps, full reorthogonalisation) on the averaged operator for λ_min and its vector.
   - **Error.** Split halves or batch means, and label the result **numerical**.
   - **No P93 certificate.** It cannot conclude at any affordable N (table above).
   - **Cost per check.** N SVDs plus N·(k + t) applications of 8n³ flops. At 1000×1000: 8.1 s per sample and 0.29 s per application on 4 CPU cores. With N = 64 and t = 60, that is 64·8.1 + 64·91·0.29 ≈ 2.2·10³ s on CPU (37 min); a GPU makes it minutes. The Lanczos phase dominates, at N applications per step. Run it once per layer shape and damping, not per step.
   - **Damping.** The rank-2 limit has negative windows at ε₀ ∈ (0, 0.011), (0.21, 0.71), (2.36, 10.7) and (48.3, 66.7). Read J at the executed ε and never extrapolate in ε₀ below 301. The engine's ε₀ ~ 10⁻⁷ sits in the first window, which is effectively ε = 0.
4. **The negative-direction test is the useful output.** In all three counterexamples the non-certified λ_min was robustly negative across halves: −9.64, −4.83, and the 513×513 array. Report the witness direction.

## Lean candidates tied to the engine

1. `quintic_h_deriv_rational`: h′(1/2) = (√2·q(1/√2) + q′(1/√2))/2 < 0 and the (6.10) recurrence for q(√r)/√r and q′(√r) at rational r. It yields α_h and β_h for h = 2, 4, 8 and c₄, c₈ < 0, the exact numbers behind the refuted premise text, next to `QUINTIC_DECREASING_AT`.
2. `cross_corner_derivative` (P91 (34)): the missing-corner entry of DQ at [[0, aᵀ], [b, 0]] equals (Aq(A/R) − Bq(B/R))/(A² − B²). It is a finite matrix-polynomial identity, and it is the mechanism the `QUINTIC_MONOTONICITY` text must state.
3. `complete_hr_share` (P92 (6.6)–(6.7)): Σ O_i Hᵀ O_i = 2H − hP_S H for complete HR systems, so the transverse coefficient is ((h+2)α + (h−2)β)/2h. This verifies the structured-counterexample statement the engine records.
4. `ns_universal_damping_301` (P92 (9.4)–(9.8)): |q′(t) − A| ≤ AK₀t² on [−1, 1] gives ε₀ ≥ 301 ⇒ sym J ⪰ 0 for any law. It is the only law-free positivity rule and replaces P82's 310.
5. `one_svd_sym_derivative` (P93 Thm 1, (2)): sym DΦ_ε(G) = (T − ½(v⊗u + u⊗v))/s with T given by divided differences. It verifies the operator `mean_susceptibility` will call.

## Follow-up prompts for gpt-6-pro (new chats, in dependency order, no overlap)

Common block for every prompt below (paste it at the top):

> **Setting.** p(t) = 3.4445t − 4.7750t³ + 2.0315t⁵ (exact decimals), q = p∘p∘p∘p∘p. For G ∈ ℝ^{m×n} with thin SVD
> U diag(s) Vᵀ and ε ≥ 0, Φ(G) = U diag(q(s_i/(‖G‖_F+ε))) Vᵀ. For G ~ N(0, Σ), J_Σ = d/dμ E Φ(μ+G)|₀; "positive" means
> sym J ≻ 0. Facts: q > 0 on (0,1], q(t) ≥ (17/25)t on [0,1], q′(0) = a⁵ ≈ 484.9 = max|q′| on [−1,1]; q′ first
> vanishes at t* ≈ 0.0041114; h(u) = √u·q(√u) has h′ < 0 on 11 t-intervals of (0,1] (the first [0.00621, 0.00801];
> also at t = 1/√2: h′(1/2) ≈ −0.15667). J = E DΦ(G) for ε > 0 or rank Σ ≥ 2. Give complete proofs; label every
> claim proved / heuristic / numerical with explicit constants; if a target is false, give a counterexample with
> rigorous enclosures and the strongest true replacement. Results will be formalised in Lean 4 + Mathlib.

**Q1 — two-sided Kronecker with bounded condition numbers.**
- Known (proved): for independent entries G_ij ~ N(0, V_ij), the diagonal susceptibility j_ij can be negative, even for
  separable V = a cᵀ. The separable counterexample has row and column variance ratios ~10⁶⁴·κ: a corner of variance κ,
  two arms of total variance 1 each, and a bulk of total 1/κ that dilutes the Frobenius norm, so that both arm singular
  values land where h′ < 0. Positivity is proved for one-sided V_ij = a_i (bound (17/25)/(η + √(1+2a_i/S)), η = ε/√S)
  and for iid entries. Referee numerics: the same family at d = 1000 with κ = 0.0376 (condition number 37.6 per side) is negative: j₀₀ = −0.112 ± 0.019, so any such K is below 37.6.
- Ask:
  1. Is there K > 1 such that V = a cᵀ with max a/min a ≤ K and max c/min c ≤ K gives j_ij > 0 for all m, n and ε ≥ 0?
     Find the largest such K, or an explicit K with a proof, plus a lower bound on √S·j_ij.
  2. Otherwise, give the sharp condition in terms of the two spectra (for example a "no dilution" condition bounding
     the share of S outside the top block), and the counterexample showing it is sharp.
  3. Give the same for Σ = A ⊗ C with A, C positive definite (this reduces to separable V by bi-orthogonal equivariance).

**Q2 — the rank threshold for Gaussian factors.**
- Law: Σ = FFᵀ, where F ∈ ℝ^{mn×k} has iid N(0,1) entries. Hence, for every unit w, Fw is an m×n matrix with iid N(0,1)
  entries, and J₀ = E[χ_k⁻¹]·E_{w∈S^{k−1}}[DΦ₀(Fw)]. (Proved: J₀ is the δ → 0 limit of J at FFᵀ + δI, and both signs
  occur on open sets of F for every k ≥ 2.)
- Numerics, 5–8 draws per cell, at 4×4, 8×8, 6×10, 16×16 and 4×32: k = 2 is indefinite in 34/34 draws (λ_min·rms −0.05
  to −11.6); k = 3 in 13/34; k = 4, 6, 8, 16 and 31 are positive in 154/154 (λ_min·rms ≥ +0.17, growing with k to
  ≈ 1.5–2.4 at k = 31).
- Ask:
  1. Prove that for k = 2, P(sym J₀ indefinite) → 1 as min(m,n) → ∞ with m/n fixed, or for all m, n ≥ 2 with an
     explicit probability bound.
  2. Prove that for k ≥ 4 (or the smallest k you can reach), P(sym J₀ ≻ 0) → 1, with an explicit margin.
  3. Explain k = 3, and give the limiting λ_min/‖F‖_F as min(m,n) → ∞ for each fixed k (a free-probability /
     Marchenko–Pastur computation over the ray family is a natural route).
  4. Say which deterministic property of F (beyond rank) the proof uses, so that it can be checked on a sampled F.

**Q3 — a one-sided certificate that is feasible at d = 10⁶.**
- Known (proved): with H(w) = e_{k,1}·sym DΦ₀(Fw) (bounded by B = 1024·e_{k,1}/σ_min(F)), matrix Bernstein plus a
  Schur complement and randomized Lanczos gives a valid lower bound on λ_min(E H). Implemented at m = n = 64, k = 31,
  with F Gaussian, the true λ_min·rms is +3.98. The certified error at N = 1000 is ρ·rms ≈ 260, so N ≈ 6·10⁷ is
  needed, and 625 Lanczos steps of N operator applications each. Even the true E‖H − cI‖² needs N ≈ 5·10⁶. The spread
  comes from single-sample eigenvalues up to a⁵·e_{k,1}/‖Fw‖ ≈ 500/rms on singular modes near 0, which are
  *positive*. The negative single-sample eigenvalues come from q′ < 0.
- Ask:
  1. Build a certificate for λ_min(E H) > 0 that uses only *lower* operator bounds. For example, the spectral
     truncation H ⪰ min(H, cI) drops the large positive tail; then concentrate with intrinsic-dimension or empirical
     Bernstein.
  2. Give explicit bias, variance and sample counts N(margin, m, n, k, η) and the Lanczos/Krylov cost, with the
     failure probability.
  3. Target: N ≲ 10³ and ≲ 10⁵ applications of the one-SVD operator at m = n = 1000, k = 31, for a margin of
     ≈ 1/rms. If that is impossible, prove a lower bound on N for any estimator based on i.i.d. ray samples.

**Q4 — the sign of the damped rank-two limit.**
- Law: Σ = ½P_S in ℝ^{2×2}, S = traceless symmetric matrices, ε = ε₀. The transverse eigenvalue is
  Λ(ε₀) = √2 ∫₀^∞ r e^{−r²/2}/(r + √2ε₀) · q′(r/(√2(r + √2ε₀))) dr; the longitudinal one is positive.
- Numerics: Λ changes sign at ε₀ ≈ 0.011, 0.209, 0.711, 2.357, 10.72, 48.29 and 66.71 (negative first, positive
  beyond 66.71 up to 1000). Proved: Λ(60) < 0; universal positivity holds for ε₀ ≥ 301 for any law.
- Ask:
  1. Prove the sign changes are tied to the sign windows of q′ under the map ε₀ ↦ t ≈ 1/(√2(1 + √2ε₀·c)); give the
     exact count and certified locations.
  2. Find the sharp ε* for 2×2 Gaussian laws: is it attained by this law at ≈ 66.71?
  3. Give the dimension-uniform ε* (known: 110 < ε* ≤ 301), or improve both bounds.

