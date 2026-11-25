# Referee verdict: kappa_tok_jvp.md (tok.weight, backward + JVP width limit, dense proxy)

My scripts and logs are in results/pro_answers/kappa_tok_jvp_referee.d/: basic.py (h, Stein, Adam, token-law and event probabilities),
threerow.py (an id in two step rows, solved exactly), offmean.py, offmean.log, offmean2.log and stats.py (the engine's
off-event replica over particle seeds). Nothing in /home/user/wt-tok or /home/user/initlaw was edited.

## 1. The x_ac formula: SURVIVES

- **h(e):** h(0) = 0.7978845608 = sqrt(2/pi) to all digits. The by-parts form matches direct quadrature of
  2 int phi e/(z+e)^2 to 1e-13 at e = 1e-6 .. 10. The derivation by parts is correct.
- **Adam's first step:** torch.optim.Adam (bias-corrected, lr 1, eps 1e-8) gives exactly -g/(|g|+eps) on gradients
  from 1e-9 to 5. So psi_eps and h are the right eps correction: E[psi'(G)] = h(e)/s with e = eps/s.
- **Stein:** for jointly Gaussian (d, G), a Monte Carlo of E[d psi_eps(G)] (4M draws) matches Cov * h(e)/s at
  e = 0, 0.3 and 2. The largest gap is 0.8 se.
- **V'_v and the class contractions:** r_tau . r_tau' = [y = y'] - 1/K gives V'_v as Var over W of G_v per coordinate,
  and N cancels except in e. a is the first-order cross-entropy decrease sum (pi_c - 1/K) x_c, and b is the
  quadratic form of the softmax Hessian I/K - 11^T/K^2 at zero logits. Both are invariant to the out-class shift.
- **Concentration:** per-coordinate concentration of [J^T J]_ii onto Pi is the one step that is not exact. It is
  tested correctly: `finite_tok.conditional` applies Stein per coordinate with the actual [J^T J]_ii, not the pooled
  Pi. I re-ran `cmp_grams.py`: rms z of the tangent blocks is 0.99-1.15, and the HS sum is 1.6253 vs 1.6264 +- 0.028
  (n = 512) and 1.6356 +- 0.021 (n = 1024), as reported.
- **Label:** the Master-Theorem step is H, as the report says.

## 2. Two-row decomposition: SURVIVES (with a better bound)

- **Structure:** the recursion's block (i, j) depends only on rows i and j:
  - attention is within a row, and the joint (q, k) law is restricted to rows i and j;
  - RMSNorm and SwiGLU act on Gram entries and diagonals only;
  - the tangent's initial Gram o o^T restricts the same way.
  A tangent injected into a third row never reaches rows i, j.
- **Held row sharing ids with two step rows:** each id's HS block lives in (held, r). A second coincidence with
  another row changes no Gram inside (held, r), so the decomposition is exact.
- **Executed check** (threerow.py, a' = 15, t1 = 3, t2 = 20, S = 2048): I solved the held row and both step rows
  jointly. Its HS blocks match the two 2-row problems to max|diff|/max 1.4e-4 and 5.6e-5, and its SS within-row blocks
  to 4e-4 and 1.7e-4 (Monte Carlo level).
- **Dropped cross-row SS block:** this block is not small. Pi(t1, t2) = 0.944 against a diagonal of 0.993, so it sits
  near its Cauchy-Schwarz bound: the shared xi dominates both tangents. For such an id, averaged over 400 Zipf target
  draws:

  | cross-row block | E[a] | E[b] |
  |---|---|---|
  | dropped (as in the report) | +2.2% vs exact | +2.0% vs exact |
  | at the +Cauchy-Schwarz bound | -3.1% vs exact | -3.4% vs exact |

  The truth lies between the two settings, about 40% of the way from dropped to the + bound. Scaling the report's
  +bound shifts (-0.41% for a, -0.30% for b) by that factor puts the real effect of dropping the block at about
  **+0.17% on E[a] and +0.11% on E[b]** at B = 256. This is inside the stated bound.
- **Correction to the report:** the "negative side" is irrelevant, because the true cross block is positive and near
  the + bound. The bound can be stated one-sided: dropped >= exact >= +CS.

## 3. T1 under decay

- **Limit claim (off the event, decay contributes Var -> 0; T1 survives in the limit): SURVIVES.** The argument holds:
  W is independent of J and x0, so Var = lam^2 omega^2 |J x0|^2 / n^2 -> 0. The decay_check numbers fit this: a's
  per-seed sd scales like n^-1/2, means are 0 within se, and n * b_full stays constant.
- **Engine claim ("off-event a 1e-4..3.5e-4, not shrinking with V"): FAILS as stated. It is finite-V noise with mean
  zero, not a `_Line` / `line_decay` bug.** This uses the same off-event batches (seed 4, no shared id, K = 512),
  wd 0.1, h = 0.05, with particle seeds varied:

  | V | replicas | mean a | t | sd a |
  |---|---|---|---|---|
  | 24 | 40 | +3.3e-5 +- 8.1e-5 | +0.40 | 5.1e-4 |
  | 32 | 30 | +6.1e-5 +- 6.2e-5 | +0.99 | 3.4e-4 |
  | 48 | 25 | -1.5e-5 +- 8.7e-5 | -0.17 | 4.3e-4 |
  | 64 | 37 | +1.3e-5 +- 4.7e-5 | +0.29 | 2.9e-4 |

  - **Mean:** zero at every V.
  - **Shrinking:** the sd falls with V. A log-log fit gives slope -0.47 +- 0.16, consistent with V^-1/2 and 3 sigma
    away from 0. The report's five single draws at seed 4 cannot show non-shrinkage.
  - **Linear in c:** fdot is linear in c, with a at h and h/2 equal to 1e-4 relative. This matches the theory's
    linear decay term W J(-c lam x0), read through V particles.
  - **Without decay:** a is about 1e-14..1e-12, reproduced.
- **Size of the noise:** the report says "order 3%" of the on-event mean. It is about 8% at V = 64 (sd 2.9e-4 against
  an on-event limit mean of about 3.7e-3 at K = 512) and about 5-6% at V = 128 if it scales as V^-1/2. Correct the
  statement to "~5-10%".
- **New minor finding (engine):** the off-event b (the product of the two halves) has a small positive bias, not mean
  zero:

  | V | 24 | 32 | 48 | 64 |
  |---|---|---|---|---|
  | b bias | +1.3e-7 | +5.8e-8 | +8.1e-8 | +6.1e-8 |
  | significance | 5 sigma | 3 sigma | 5 sigma | 7 sigma |

  It decays like V^(-0.7 +- 0.23). It is about 1e-4 of the on-event b (3.5e-4..1.4e-3), so it does not matter for
  kappa. It is the engine's analogue of the O(1/n) b_full leak: the halves are not exactly independent under decay.

## 4. Validation and results

- **Limit vs finite-width a (-5.0 / -1.4 / -0.6%): NARROWED.** The numbers reproduce from ab_cond_*.pt: n = 256 is
  -5.0% +- 1.7% (4 seeds), n = 512 is -1.4% +- 1.2%, n = 1024 is -0.6% +- 1.4% (4 seeds).
  - Only n = 256 is resolved from zero. The data are consistent with O(1/n), but do not demonstrate it.
  - b of the mean at n = 1024 is -0.9% +- 0.34% (4 seeds) and does not shrink from n = 512 (-0.75% +- 1.7%).
  - Corrected statement: "consistent with convergence to the limit, |a - a_lim| <= ~2% at n >= 512; the rate is not
    resolved".
- **Engine paired comparison: SURVIVES.** From the log: a is -0.23% +- 6.6%, b is +0.20% +- 1.0%, kappa 0.1815 vs
  0.1823.
  - Minor: the "per replica b within 1-5%" is up to 5.8% (replica 3: 3.486e-4 vs 3.295e-4).
  - The engine's per-replica a scatter (e.g. replica 7: 1.9e-3 / 4.0e-3 / 0.65e-3 at V/2, V, 2V) is the same finite-V
    noise as in section 3.
- **B = 1 kappa = 7.996e-3: SURVIVES.** Recomputing from the strata gives 2.905e-5 / 3.633e-3 = 7.997e-3. My Monte
  Carlo (2M) gives P(event) 0.02017 against the exact 0.0201506, and P(clean | event) 0.9714 against 0.97172.
- **B = 256 kappa = 7.848e-3: SURVIVES**, with the cross-row correction from section 2 (about +0.17% / +0.11%,
  negligible).
  - Cross-id terms in b are included: strata.py sums x over ids before b, so "b linear in m" is a real result.
  - Small oddity: E[a | m = 1] = 2.55e-3 +- 0.37e-3 is 2.8 sigma below the B = 1 clean-single 3.59e-3, which should
    have the same law. a/m for m >= 2 is 3.45-3.79e-3. This is one outlier among 13 strata and does not move the
    totals.
- **Token law (68% vs 15%): SURVIVES.**
  - Uniform tokens: 1 - (1 - 1/K)^8192 = 0.1503.
  - Zipf (1/k) tokens: sum_k pi_k (1 - (1 - pi_k)^8192) = 0.6768.
  - `DataLaw.zipf` confirmed: uniform tokens, Zipf targets only.
  - 32 * 0.1503 = 4.81 coincident held positions per replica, against the reported 4.79.

## Summary

| claim | verdict |
|---|---|
| 1. x_ac formula: Stein, h(e), V'_v, class contractions | SURVIVES |
| 2. Two-row decomposition | SURVIVES; the dropped cross-row SS block is +0.17% (a), +0.11% (b), and the bound is one-sided |
| 3a. Decay vanishes off the event in the limit; T1 survives | SURVIVES |
| 3b. Engine off-event a "does not shrink with V" | FAILS: mean 0, sd ~ V^-1/2, finite-V noise, not a decay bug; noise is ~5-10% (not 3%); new: a small positive b bias (~1e-7, about 1e-4 relative) |
| 4a. Finite-width convergence -5.0 / -1.4 / -0.6% | NARROWED: only n = 256 resolved; consistent with, not demonstrating, O(1/n); b at 1024 is -0.9% +- 0.3% |
| 4b. Engine paired -0.2% +- 6.6% / +0.2% +- 1.0% | SURVIVES (per-replica b up to 5.8%, not 5%) |
| 4c. kappa at B = 1 (7.996e-3) and B = 256 (7.848e-3) | SURVIVES |
| 4d. Token law 68% / 15% | SURVIVES |
