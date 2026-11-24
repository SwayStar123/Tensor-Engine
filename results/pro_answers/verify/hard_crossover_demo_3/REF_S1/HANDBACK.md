# Referee report on S1 (block 0's token readers in training)

My scripts and logs are in `<scratch>/work3/REF_S1/`: `consts.py`, `t12.py`, `t12b.py`, `t32mc.py`, `probecheck.py`, `probe2.py` and `rho_width.out`, each with its `.out`. I used numpy only, on one thread.

## Verdicts

| Claim | Verdict | My numbers beside S1's |
|---|---|---|
| Constants | CONFIRMED | π₂ = 0.0077317 (1/π₂ = 129.34). π₂/π₃ = 32.727 (h 50.4). 1/p_max = 24.652 (h 37.7). Stage 0: P_Ḡ 35.76, ρ² 71.0, P_N 125.3; with token-blind noise P_N is 129.3. Mapping the 674 NaN βs to 0 instead of 1 changes nothing. |
| T1.1 | CONFIRMED | E s = π₂ and E Σp_u p_v K_uv² = π₂ + (1−π₂)/n both follow directly. |
| T1.2 inequalities | CONFIRMED, with notes | (1) The bias-corrected Adam bound c_A(t) = (1−β₁)/(1−β₁ᵗ)·√((1−β₂ᵗ)/(1−β₂))·√(Σ_{k<t}(β₁²/β₂)ᵏ) rises monotonically from 1.000 to 1.1649, so 1.165 is valid and slightly loose. It holds for any gradient sequence, including zero gradients, so the "13·lr for absent rows" remark adds nothing. (2) The step \|v/\|v\| − w/\|w\|\| ≤ 2\|v−w\|/\|w\| is correct. (3) Decoupled weight decay drops out of s exactly, because s is scale-invariant. The displacement in the rescaled frame grows by Π(1−lr·wd)⁻¹ ≤ 1.006 to t = 20, which is negligible. The gain's (1+a)/(1−a) factor is right: in the probe's groups, `attn_norm` has lr = base and wd 0.1. (4) Missing factor: init row norms are √n(1 ± 1/√(2n)), about ±4% at n = 256. The bound needs a p-weighted average of √n/‖e_u(0)‖. |
| T1.2 values at base 2⁻⁸ | CONFIRMED | s ≤ 0.0096, 0.0156, 0.0457, 0.0696 at t = 4, 8, 16, 20 (Λ = 1, 3.6, 11.5, 15.5), and 0.0766 at t = 21. With the exact c_A(t) and decay included: 0.0093, 0.0143, 0.0387, 0.0577, crossing 0.071 at t = 23. |
| Base 2⁻⁷ and 2⁻⁹ (not given by S1) | Computed | Last step at which s < 0.071 is guaranteed: t = 12 at base 2⁻⁷, t = 35 at base 2⁻⁹. |
| "No collapse is possible before t = 21" | CORRECTED | See the section below. |
| T1.3, `w1`/`w3` rebound | Labels fine (heuristic, numerical) | Not re-run. |
| T2.1 | CONFIRMED | The algebra is exact for K = I. |
| T2.2 formula | CONFIRMED as a ratio of expectations at fixed counts c = Pp | Poisson counts move the c_uμ_u² term into the noise side: about +7% noise at stage 0, so ρ² is about 66, not 71. |
| T2.2 probe check | CONFIRMED numerically, but CORRECTED in meaning | I get 193 cells, mean log2 −0.007, sd 0.132. ρ² ≥ 10: sd 0.039. ρ² < 10: sd 0.243, worst case 0.73. q/k/v only (115 cells): sd 0.155. The probe's ρ², P_Ḡ and P_x^w are themselves the signal/noise split of the same quadratic form, so agreement is nearly an identity in expectation. It shows the estimators are consistent and cross-position noise correlations are negligible. It says nothing about the token tables. (Using P_Ḡ alone gives sd 0.38; P_x alone gives a −2.4 octave bias.) |
| T2.3, `wv` P_Ḡ = 32.73 "passes at every t" | CORRECTED | The medians match to within 4% at t ≤ 8 (32.5, 32.4, 32.4, 33.4, 34.0). At t = 16 the median is +16% (38.1) and at t = 32 it is +11% (36.3). At cell level the value 32.73 lies inside the 2-SE band in 1/3, 1/9, 1/3, 1/3, 7/9, 0/9 and 0/3 cells at t = 0, 1, 2, 4, 8, 16, 32. Cells range 29–53 and one seed sits at 37–38 from t = 0. Correct statement: "32.7 is the population value; measured medians are within 16% of it at all t ≤ 32; realised values scatter about ±30%, and up to +60%, and that scatter is not explained." |
| T2.3, stage-1 fail | CONFIRMED | `wq` 56.3 (t = 4) and 53.8 (t = 8), `w1` 49.1, `wk` 28.2. |
| T2.3, stage-2 "envelope 352" | REFUTED as a bound | The probe's in-batch counts exceed it: `wq` row count 681 (w256_s2, t = 32) and 842 (w1024_s2, t = 16). The pooled maximum is 2786. Fitting the front to k ≈ 4–15 is chosen after seeing the data, not a prediction. |
| "Rare tokens carry more residual energy" refuted | CORRECTED | Only the logit-level mechanism under a unigram-level model is refuted. The probe's block-0 cotangent energy per occurrence does weight rare tokens or positions at t ≥ 8: P_x^w is 215 to ∞ in all 27 t = 8 cells, and `wq` is 1673–2083 at t = 32, against 127–132 unweighted. The effect is real; S1's cause for it is unproven (see T2.5). |
| T2.4 | REFUTED as a law, kept as a partial mechanism | See the section below. |
| T2.5 | CORRECTED | See the section below. |
| T3.1 | CONFIRMED for K = I | For the real Gram, R ≤ λ₁/tr S with measured eigen-share 0.042–0.053 gives only P ≥ 18.9 (h ≥ 29). The 24.65 floor holds for K = I and, by T3.2, in expectation. The smallest of 603 pooled in-batch values is 25.98 (row form 26.66). The largest is 2786 pooled and 1952 row; S1 quotes 1952 as the pooled maximum. |
| T3.2 | CONFIRMED | My Monte Carlo at P = 262,144, real unigram counts, 24 seeds, reporting n(R_raw − R_tok)/(1 − R_tok): white 1.04 ± 0.08 (n = 256) and 0.86 ± 0.14 (n = 1024); token-blind mean 0.90 ± 0.14 and 0.59 ± 0.32; rare-weighted 0.99 ± 0.02 and 1.00 ± 0.03. It holds in expectation. The per-step scatter is 0.4–1.5 in units of 1/n. |
| Width statement | CORRECTED | See the section below. |

## 1. The t = 21 reading

The 0.071 threshold is round 2's white-cotangent threshold for h ≤ 128 (uniform-κ model: 0.074). It is not the probe's collapse, which is h ≲ 43. Even the uncollapsed `wv` sits at h ≈ 50, already below 128.

- **Mean (signal) cotangent.** S1's own T2.3 says `wv` carries one. With a uniform off-diagonal κ, P = 28 (h 43) needs s ≈ 0.030. Dropping below the token floor (P 24.65) needs s ≈ 0.036. The bound excludes these only through t = 12 and t = 13 at base 2⁻⁸; through t = 8 and 9 at base 2⁻⁷; through t = 20 and 23 at base 2⁻⁹.
- **White cotangent.** h ≤ 43 needs s ≈ 0.17. The bound excludes it through t = 30 at base 2⁻⁸ (17 at 2⁻⁷, 56 at 2⁻⁹).
- The uniform-κ map from s to the fan is a model, not a worst case.

Correct statement: "The proved bound rules out mean-share collapse for about 12 steps (signal-dominated) to about 30 steps (white) at base 2⁻⁸. 'Before t = 21' holds only for the white h ≤ 128 criterion."

## 2. T2.4

No constant was fitted: the 3 comes from the rendered init 1/(3n), and 2/π from the sign step (Bussgang). But:

- The toy has premises (b)–(d) built in, so it checks only the arithmetic of the recursion.
- On the shipped path (the harness) the increment is low by 0.4–0.75×. The uniform part is over-predicted at t = 64 (1.334 against 0.961).
- At the demo shape it fails by 1.3–9×. Probe `wq` P_N is 1244, 404, 1775 and `wk` is 709, 219, 427 at t = 8, 16, 32, against 140, 168, 200 from the law.
- `wv` has no QK-norm, yet its P_N is 206–235 at t = 16–32 against 129. So the noise rise is not mainly norm growth.

It must be reported as a failed quantitative law. The t = 128 and t = 512 values (253–386) cannot be used as values or as a "noise-side" row.

## 3. T2.5

The sequence-start mechanism rests on one harness seed at CPU shape (S 128, where positions < 4 are 3% of positions; at S 1024 they are 0.4%). The probe records nothing per position.

What the probe supports: at t = 8, ρ² median 0.7–2.3 with jackknife SEs of 20–200%, and P_x^w much larger than the unweighted P_x. That means the noise is concentrated on few or rare-token positions. "Sequence-start" at the demo shape is untested.

The 2576 cell is confirmed as I recomputed it: ρ² 0.14 ± 0.30, P_Ḡ 277, P_x^w 2845, P_in row 842.

## 4. Width

The P_Ḡ medians are width-free, as S1 says: 32.5 / 37.3 / 34.0 at t = 8 and 44.2 / 38.4 / 36.1 at t = 16 (widths 256 / 512 / 1024).

The in-batch count is not width-free at t = 8–16. Per-seed medians are 49–56 at 256, 58–86 at 512 and 72–104 at 1024; every 1024 seed is above every 256 seed. At t = 16, ρ² medians are 79 / 49 / 16 and P_x^w medians 229 / 196 / 1388. Before t = 8 it is width-free (33–38).

## The central conclusions

**(a) Partly supported.**
- The floor h ≥ 37.7 holds for K = I. With the measured Gram, the proved floor is h ≥ 29.
- "`wv` = 32.7 at every measured step" must become "within 16% in the medians; cell scatter of about ±30%, up to +60%, unexplained".
- "`wq`/`wk` signal rise unexplained" is correct. Add: the noise count's rise is also unexplained (T2.4 fails).

**(b) Not supported as stated.**
- h/n does fall with width at the medians.
- "≤ 1.14 at 2048" is arithmetic on clock N's P = 386, a law that fails.

Measured ratio √(1+h/n) for in-batch row counts at t = 8–16:

| Quantile | 256 | 512 | 1024 |
|---|---|---|---|
| Median | 1.15 | 1.10 | 1.06 |
| 90th percentile | 1.36 | 1.25 | 1.21 |
| Maximum | 2.13 | 1.66 | 2.00 |

At 256, t = 17–32: median 1.20, 90th percentile 1.68, maximum 2.46.

For the quoted fans, h 40–300 gives 1.075–1.47 at 256 and 1.010–1.071 at 2048. The excursion h 2600 gives 3.34 at 256 and 1.51 at 2048.

Honest statement: at 2048, about 1.03–1.07 for typical steps if fans stay width-free. That premise is contradicted at t = 8–16, where in-batch counts rose about 1.5× from 256 to 1024. Isolated steps reach about 1.5 or more. Nothing is measured at width 2048 or after step 32.

## Statements that must not appear in the final answer

- "No collapse is possible before t = 21", unqualified.
- "Weight decay drops out", unqualified. Say: it drops out of s exactly and changes the bound by at most 0.6%.
- "`wv`'s signal count is 32.7 at every measured step."
- "The two-part law is confirmed on 195 probe cells" as evidence for the token tables. It is an estimator-consistency check.
- "Norm growth reaches P_N 200–370", and any clock-N value at t = 128 or 512 used as a prediction or a ratio-table row.
- "Stage-2 envelope 352 (h 552)" as an upper bound.
- "Rare tokens carry more residual energy: false." Only the logit-level unigram mechanism is refuted.
- "Excursions are sequence-start positions" as a demo-shape fact.
- "Token-level counts are width-free", applied to in-batch or noise counts.
- "h/n falls as n^-0.82 on the noise side."
- "√(1+h/n) ≤ 1.14 at 2048 even for the norm-clock fan" as a bound on these reads.

## Labels to change

- **T1.2:** proved, given the stated premises: per-coordinate Adam bound and init row norms ≈ √n.
- **T2.2:** an identity in expectation at fixed counts; the probe check tests estimator consistency.
- **T3.1:** proved for K = I only.
- **T3.2:** proved to first order, Monte Carlo confirmed.
- **T2.4:** heuristic, and it fails at both the harness and the probe.
- **T2.5:** numerical, one CPU seed; its mechanism is untested at the demo shape.
