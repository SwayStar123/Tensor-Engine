# Referee report: P49 retry (`results/pro_answers/p49-retry.txt`)

**Verdict.** No claim is WRONG and there is no proof gap that changes a result. The headline counterexample holds:
at rho = 1/2, eta = 1/20, target 1, beta = 2/3, the exact fixed-S limit has K_eff^{*,3}(S-1) = 1 and
P_max^{*,3}(S-1) = 1 for every S >= 600 tested. The answer is still **partial**: it determines none of the three
requested sharp thresholds.

Two points of context, relative to the project rather than the prompt:

- The refutation repeats the old answer's (eta = 1/100, already in `docs/findings_log.md` 2026-11-10) at a larger eta.
- Its new comparison exponent E_T (18, 108, 572) is **weaker** than the old answer's zeta_T (15, 103, 565), which the
  repo already records. E_T - zeta_T = 2T - 1.

## Verdict table

| Claim | Label | Verdict | Reason |
|---|---|---|---|
| Status: sharp convergence, equicorrelation, constant targets | OPEN | CORRECT | Only a sufficient bound; no equicorrelated obstruction. |
| Status: sharp convergence, equicorrelation, full (L) | OPEN | CORRECT | Same. |
| Status: sharp convergence, class (G) | OPEN | CORRECT | Sufficient 3/(4E_T) vs obstruction 3/(4T). |
| Status: critical constant-target macroscopic spread for all T | REFUTED | CORRECT | Confirmed numerically (below). |
| Thm 1: uniform all-T comparison (31)-(37), E_T (30) | PROVED | CORRECT | Recurrences (31), (45), (48) and (49) re-derived; the closed forms for v_t, q_t, x_t and E_T check. E_2 = 18, E_3 = 108, E_4 = 572. The exponent comparisons need x_t >= q_t and x_t >= y_t; both hold. Weaker than the old answer's zeta_T (E_T = zeta_T + 2T - 1). |
| Lemma 1.1: dictionary concentration (38)-(42) | PROVED | CORRECT | Lipschitz count (j+1)/sqrt n is right. Wick centring bound (2m-1)!!/n holds, since every non-planar term is O(n^-2). The extension cost (41) is right. (40) was not re-derived; it enters only through e^{-kappa n/2}. |
| Lemma 1.2: coefficient bounds (44)-(45) | PROVED | CORRECT | Every constant in (44) was re-derived, e.g. b: 512V^2 + 4096V^3 <= 4608V^3. |
| Lemma 1.3: stability (46)-(48) | PROVED | CORRECT | The delta b constant was checked (13312 V^2 Y + 136 V^3 eps <= 14000 [...]). The other constants in (47) are only sketched but hold with the tight counts. Any slack is absorbed by K = 10^12 (1+L). |
| Thm 2: (G) compression, (51)-(56) | PROVED | CORRECT | (G) at k = S gives <= 1/delta_0 classes. r = O(sqrt d) and eps = e^{-1/d} check. |
| Thm 3: alternating family (57), iff theta^T/sqrt n -> 0 | PROVED, sharp | CORRECT | Reduction (61)-(65) re-derived: f_p = -b tanh g, and the b' expansion (64) is exact. Sufficiency constants check: 83theta d, 25000theta d, 41D_T/24999 < 1. Linearisation (69) and boundary law (70) check. The necessity polynomials (72)-(73) have no atom. Sharp **for this one family only**. |
| (74): class obstruction gamma >= 3/(4T) | PROVED | CORRECT | Follows from Thm 3. Called "new", but the old answer's section 3.2 already had it. |
| Prop 3.1: one-type part of (G) | PROVED | CORRECT | delta_0 > 1/2 gives one class. The delta_0 = 1/2 two-prefix argument is right. |
| Thm 4: third-step concentration under A <= 1/5000 | PROVED | CORRECT | Confirmed numerically (below). |
| Lemma 4.1: b^{*,2} = aA w - aB t (78) | PROVED | CORRECT | Matches the exact limit recursion to 3e-16 (float64) and 5e-51 (mpmath), at S = 12 and 30 and two (eta, rho). |
| Lemma 4.2: (80)-(87), lambda_S = kappa* S^{28/3} | PROVED | CORRECT | tau, psi, Sum tau and g identities are exact (residual 1e-49). The scalar a beta_S zeta_S / lambda_S is 0.064, 0.42, 0.79, 0.989, 0.998 at S = 400, 1600, 10^4, 10^6, 10^7, so it tends to 1. |
| Lemma 4.3: profile v_A, R_A > 0 (88)-(99) | PROVED | CORRECT | Moment-derivative constants re-derived: 44, 288, 2592, 2224. R_A = 1.99691 (bound 0.316). v_A'(1) = 0.99986. The finite-S column sums 1^T N_S equal (a beta zeta / lambda_S) v_A(q/S) to about 0.3% at every tested y. |
| Lemma 4.4: s^{*,3} / (lambda_S^2 S) -> h_A (100)-(108) | PROVED | CORRECT | (104) is exact: s^3 matches its quadratic term to 1.6e-10 at S = 2400. The rank-one leading term (106) is off by 7.9% and falling. The amplitude converges slowly (about 0.25 of the limit at S = 2400) because of the O(S^{-2/3}) scalar corrections, which carry large constants. |
| Lemma 4.5: analytic profile forces K_eff/S -> 0 | PROVED | CORRECT | v_A(1) = 0 and v_A'(1) > 0, so the profile is nonconstant. It peaks at y = 0.37 (about 1/e), the observed argmax. |
| Lemma 5.1: softmax transfer (111)-(113) | PROVED | CORRECT | Elementary; it is the repo's `softmax_score_comparison`. |
| Thm 5A: (29) under (G), all T | PROVED | CORRECT | Combines Thm 2 with Given 17. |
| Thm 5B: critical equicorrelation, t <= 2, gamma < 1/24 | PROVED | CORRECT | (115) is S^{(2/3)18} = S^12. C_2 = e^2 C_delta. |
| Thm 5C: all T >= 3 "replacement", gamma < 1/144 at T = 3 | PROVED replacement | CORRECT, scope caveat | The content is right: 72 gamma < 1/2, and Lemma 5.1 transfers Thm 4. It is not a replacement *spread* theorem for every T: it gives spread only through t = 2 and says nothing about t >= 4. The "no version of (29)" conclusion holds for macroscopic row domains. |
| Section 6 table and hypothesis audit | (statements) | CORRECT | Honest: no sharp result is claimed for any requested class. |
| Section 7 engine mapping | (statements) | CORRECT | It does not over-claim per-weight or derivative lower bounds. |

## Counterexample check (raw output)

Scripts are in the scratchpad `ref_p49r/` folder. `limit.py` is the exact fixed-S infinite-width recursion from
Given (1), using Catalan dictionary Grams and coefficient vectors for the value path and the query/key path.

**The recursion reproduces the givens and the retry's formulas.** `check_formulas.py` checks s^1 = 0,
f^1 = 3aUCU^T 1, Given (3) for s^{*,2}, the retry's (78), and the identities in (80):

```
S=30 eta=0.05 rho=0.5
  float64: {'e_s1': 0.0, 'e_f1': 5.55e-16, 'e_s2_rel': 1.01e-14, 'e_b2_rel': 2.96e-16, 'e_tau': 6.66e-16, 'e_sumtau': 4.44e-15, 'e_g': 1.71e-13}
  mpmath : {'e_s1': 0.0, 'e_f1': 1.20e-50, 'e_s2_rel': 9.50e-50, 'e_b2_rel': 4.75e-51, 'e_tau': 4.68e-51, 'e_sumtau': 2.14e-50, 'e_g': 1.37e-48}
  s3 float64 vs mpmath: max abs diff 9.978e-19, max |s3| 1.403e-04
S=30 eta=1.0 rho=0.3   (s3 float64 vs mpmath: max abs diff 5.798e+11, max |s3| 4.822e+25)
```

**The executed network converges to the recursion.** `fw_trend.py` runs a torch float64 CPU network at S = 6,
eta = 0.4. The relative error falls as width grows, slowly, as expected under (1+theta)^{E_T} / sqrt n amplification:

```
n=500:  rel err b^2 per seed [2.056 0.358 0.671 1.008], s^3 [6.411 0.467 0.728 0.995]
n=1000: rel err b^2 per seed [0.434 0.609 0.659 0.049], s^3 [0.513 0.68  0.686 0.439]
n=2000: rel err b^2 per seed [0.142 0.599 0.654 0.377], s^3 [0.278 0.593 0.682 0.792]
n=4000: rel err b^2 per seed [0.022 0.168 0.115 0.236], s^3 [0.148 0.316 0.192 0.361]
```

**The counterexample.** `counterexample.py` runs rho = 1/2, eta = 1/20, target 1, beta = 2/3. It reports the last
row (k = S) and a half row (k = S/2):

```
eta=0.05 rho=0.5 A=18eta^3rho^2c^2=0.000140625 kappa*=1.09987e-21
S=  200 | t=2 k=200: Keff/k=1 k*Pmax=1 | t=3 k=200: Keff/k=1 k*Pmax=1.001 | t=3 k=100: Keff/k=1 k*Pmax=1.002 | range(s3 row S-1)=0.03578 lam^2S=2169 argmax q/S=0.365
S=  300 | t=2 k=300: Keff/k=1 k*Pmax=1 | t=3 k=300: Keff/k=0.8365 k*Pmax=1.551 | t=3 k=150: Keff/k=0.7598 k*Pmax=1.516 | range(s3 row S-1)=29.01
S=  400 | t=2 k=400: Keff/k=1 k*Pmax=1 | t=3 k=400: Keff/k=0.06332 k*Pmax=22.32 | t=3 k=200: Keff/k=0.1266 k*Pmax=11.16 | range(s3 row S-1)=7045
S=  600 | t=2 k=600: Keff/k=1 k*Pmax=1 | t=3 k=600: Keff/k=0.001667 k*Pmax=600 | t=3 k=300: Keff/k=0.003333 k*Pmax=300 | range=1.191e+08
S=  800 | t=2 k=800: Keff/k=1 k*Pmax=1 | t=3 k=800: Keff/k=0.00125 k*Pmax=800 | t=3 k=400: Keff/k=0.0025 k*Pmax=400 | range=8.789e+10
S= 1200 | t=2 k=1200: Keff/k=1 k*Pmax=1 | t=3 k=1200: Keff/k=0.0008333 k*Pmax=1200 | t=3 k=600: Keff/k=0.001667 k*Pmax=600 | range=6.83e+14 argmax q/S=0.367
S= 1600 | t=2 k=1600: Keff/k=1 k*Pmax=1 | t=3 k=1600: Keff/k=0.000625 k*Pmax=1600 | t=3 k=800: Keff/k=0.00125 k*Pmax=800 | range=3.327e+17 argmax q/S=0.367
S= 2000 | t=2 k=2000: Keff/k=1 k*Pmax=1 | t=3 k=2000: Keff/k=0.0005 k*Pmax=2000 | t=3 k=1000: Keff/k=0.001 k*Pmax=1000 | range=3.774e+19 argmax q/S=0.367
S= 2400 | t=2 k=2400: Keff/k=1 k*Pmax=1 | t=3 k=2400: Keff/k=0.0004167 k*Pmax=2400 | t=3 k=1200: Keff/k=0.0008333 k*Pmax=1200 | range=1.739e+21 argmax q/S=0.368
```

For S >= 600 the third update puts all of the mass on one key (K_eff = 1, P_max = 1), in the last row and in the half
row. Two-step spread is intact (K_eff^{*,2}/k = 1.000). The claimed limits K_eff^{*,3}/S -> 0 and
S P_max^{*,3} -> infinity hold, on macroscopic rows as well. The transition sits at S of about 300-400, where
lambda_S^2 S (max h_A) is about 1.

**The mechanism and profile (Lemmas 4.3-4.4).** `profile.py` and `amplitude.py`:

```
A=0.000140625  R_A=1.99691146  bound (1-1/e)/2=0.316060  R_0=2
v_A'(1) = mu_A(1)/Z_A(1) = 0.999859
min v_A on [0.01,1] at y=0.3700, value -0.499827; max h_A = 3.50898e-05
S=2400: (1/S)1^T N F_S=1.00264 (R_A=1.99691); colsum 1^T N at y: 0.02:1.9528, 0.37:-0.2622, 0.80:-0.1039 (v_A: 3.7396, -0.4998, -0.1982)
   s3 row S-1 vs quadratic term of (104): rel err (row-centred) 1.638e-10; vs leading rank-one term (106): 7.850e-02
S=     2400: a*beta*zeta/lambda_S=0.5238      S=  1000000: 0.9891      S= 10000000: 0.9976
```

The column-sum shape equals v_A to about 0.3%, scaled by a beta zeta / lambda_S (0.524 at S = 2400), and that scalar
tends to 1. The scale and profile in (100) are therefore right; the approach is slow.

## Threshold status

**None of the three requested sharp thresholds is determined.** The sufficient and failure exponents still differ:

- **Equicorrelation, constant targets.** Sufficient: gamma < 3/(4E_T), i.e. 1/24 at T = 2 and 1/144 at T = 3. There
  is no equicorrelated failure example. The only obstructions are realizability (gamma <= 1) and the universal
  rank-one first-step bound, which does not apply to this family.
- **Equicorrelation, full (L).** The same; no matching obstruction.
- **Class (G).** Sufficient: gamma < 3/(4E_T), with no logarithm. Failure: gamma >= 3/(4T), i.e. 3/8 against 1/24 at
  T = 2. The gap is large and grows with T.

The only sharp result is for the single prescribed alternating-token family (57): convergence holds iff
theta^T / sqrt n -> 0, i.e. S = o(n^{3/(4T)}), with no endpoint logarithm. That is a family result, not a class
threshold. The retry's E_T is weaker than the repo's zeta_T, so the recorded sufficient bound should stay zeta_T.

## Engine impact

**What relies on attention spread:**

- `assumptions.SPREAD_ATTENTION` (`tensor_engine/assumptions.py:1515`) is stated by `primitives/softmax.py:69`,
  `primitives/sink_softmax.py:58` and `primitives/attend.py:49`.
- The softmax rule reads its premise at `softmax.py:100-105`:
  "uniform at init, within e^{+-2M}/T for a score range <= 2M (spread attention: assumed)".
- Its remainder `SPREAD_ATTENTION_BEYOND_SAMPLE` (`assumptions.py:1496-1514`) already says "Training over a growing key
  count need not preserve it ... converged scores need not spread (findings 2026-11-10 ... 'Trained attention at the
  critical keys rate')".
- `KEY_COUNT_SCORE_RATE` (`assumptions.py:1523`) leaves the keys lr undetermined in general.

**The counterexample refutes trained spread at beta = 2/3 past t = 2.** The engine never asserts that: the premise is
stated, not discharged, and the old P49 refutation (eta = 1/100) is already folded in (`docs/findings_log.md:1239`,
`docs/findings.md:33`, `docs/todo.md:486-488`). **No engine code or assumption must change.**

Optional doc refinements:

- The findings entry can say the refutation holds for every eta with 18 eta^3 rho^2 c^2 <= 1/5000 (eta = 1/20 at
  rho = 1/2). The old answer already said "A sufficiently small".
- todo line 487 can note that the 3/(4T) failure family is sharp for that family (iff, no log).
- Do not replace zeta_T with the retry's E_T, which is larger.
