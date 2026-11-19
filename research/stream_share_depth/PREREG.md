# Does the stream's embedding : branch makeup set the branch-factor depth exponent? Pre-registration

Committed and pushed before any measurement run. Only the pilot below (seeds 40, 41) and a 2-step smoke test of
`gauge.py` ran earlier. Engine: master `9ca8e43`, unchanged. Harness: `branch_depth_exponent` / `attnres_depth` (merged
from `cl-branch-depth-exponent`), reused through `attnres_depth/run.build` (engine init, groups, `EngineOptimizer`).
Reproduction check: `branch_depth_exponent/train.py` reproduces that report's prenorm L = 4, k = −1, seed 10 run
(val 1.9637) and its AttnRes L = 4, k = +2, seed 10 run to 1e-4 nats (2.0082 against 2.0083).

## The two accounts (P134c referee, `pro-answers:pro_answers/verify/p134c.md`)

- **Share (S).** The scanned factor is the inverse embedding scale (gauge). The tuned factor keeps the trained stream's
  makeup s = ‖b_T‖ / ‖e-part of h_T‖ depth-free (b = branch part of the stream h the final norm reads; AttnRes: h is
  the final read, its e-part α₀e). Forecast: k_S(L) solves s(L, k) = s(4, k_ref). Closed form: α = ½ d log Q_T / d log L.
- **Per-step coherence (P).** The tuned factor keeps the per-step movement depth-free. Closed form: α = ½ d log S / d log
  L with the transported per-step ρ (`rho_width_batch`: 0.28–0.43, flat from 10 % of the run): exponent 0.86–0.94,
  i.e. k-slope **+0.08** on prenorm and **−0.92** on AttnRes, at every horizon. Empirical form (the user's
  "per-step-movement matching"): k_P(L) solves μ(L, k) = μ(4, k_ref), μ = mean over 9 late steps (3 at each of 50 %,
  75 %, 90 % of the run) of ‖P⊥ δb‖ / (‖h‖ · schedule), P⊥ off h per token.

k is the log₂ factor on wo / w2 init and lr over the engine's coefficients; slopes are of k\* in log₂ L (exponent =
slope + engine exponent: prenorm −1, AttnRes 0). k_ref = the prior scan's L = 4 grid centre: prenorm −1, AttnRes +2.
Forecasts use probe statistics only, never a loss. Every forecast and measured slope is computed per seed and reported
as mean ± SE over seeds (`analyze.py`); "± " below is that SE. The measured k\*(L,seed) is the vertex of that seed's val
curve (`branch_depth_exponent.analyze.fit_optimum`); the pooled-OLS slope is reported beside it.

## Pilot (seeds 40, 41; probes only; 38 runs, 2.9 CPU-h; `scan.py OUT pilot`, `analyze.py OUT pilot`)

| arm | horizon | S: share matching | P: movement matching | P: closed form (transported ρ) | stream-metric per-step Gram | elasticity d log₂ μ / dk at k_ref (L = 4, 32) |
|---|---|---|---|---|---|---|
| AttnRes | 100 | **−0.526 ± 0.087** | −0.47 ± 0.37 | **−0.92** | −0.959 ± 0.005 | +0.37, +0.16 |
| AttnRes | 400 | **−0.697 ± 0.065** | −0.55 ± 0.07 | **−0.92** | −0.768 ± 0.026 | +0.10, +0.14 |
| prenorm | 400 | **+0.590 ± 0.088** (one seed extrapolated) | +0.32 ± 0.16 | **+0.08** | +0.265 ± 0.013 | −0.01, +0.18 |

Pilot facts that shape the rules:
- μ barely responds to k (elasticity ≤ 0.37; prenorm L = 4: −0.01 ± 0.02). This is the saturation the share account
  predicts, and it makes movement matching ill-conditioned. So the per-step account is judged on its closed form; the
  movement-matching forecast is reported, and used for a verdict only where its anchor elasticity is resolved (> 2 SE
  from 0 at L = 4).
- The stream-metric per-step ρ (0.06–0.12 at 400 steps) is near the horizon ρ_T, not the transported 0.28–0.43: the
  per-step account's number comes from the transported metric. Reported, not judged.

## E0: gauge swap (premise; `gauge.py prenorm`, `gauge.py attnres`)

L = 4, seed 10, 400 steps, λ = 2, run A at the grid centre (prenorm −1, AttnRes +2), B = A's k − 1 with embedding init
and lr × ½, trained in lockstep on the same batches.

- **Prediction: float64 with Adam ε co-scaled (wo/w2 ε / 2 in A, embedding ε × 2 in B): max relative train-loss
  difference over the run ≤ 1e-6, final val relative difference ≤ 1e-6, stream ratio h_A / h_B = 2 at every block
  within 1e-6.** Fail voids E1/E2's premise (they are then reported, not judged).
- Reported, no prediction: ε as scanned (not co-scaled), float32 (rounding, RMSNorm finfo eps).
- **Null:** B without the embedding rescale (a real one-octave change) must differ: relative val difference ≥ 1e-3.

## E2: horizon lever (AttnRes; `scan.py OUT e2`)

100 steps (5 % warmup + cosine, base lr 2^−8 fixed), L ∈ {4, 32}, seeds 10–15 (6), k grid L = 4: 0…4, L = 32: −2…+2,
grown by 2 past an edge minimum. The 400-step side is the prior scan's runs (seeds 10–12, L = 4 and 32, parsed from
`branch_depth_exponent/REPORT.md`; per-seed slopes −0.78, −0.75, −0.75). Δb = b(100) − b(400).

| account | predicted b(100) | predicted Δb |
|---|---|---|
| S (share, frozen from pilot) | −0.526 ± 0.087 | **+0.171 ± 0.109** (exponent falls at the short horizon) |
| P (closed form) | −0.92 | **0** |

Rules (SE_c = √(SE_meas² + SE_forecast²)):
1. **Level at 100 steps.** An account is consistent if |b_meas(100) − b_pred(100)| ≤ 2 SE_c. Decisive: the predictions
   differ by 0.39, ≥ 2·√(0.087² + SE_meas²) whenever SE_meas ≤ 0.17.
2. **Horizon change.** An account is consistent if |Δb_meas − Δb_pred| ≤ 2 SE_c. The predictions differ by 0.17 ±
   0.11 (1.6 SE): this rule alone cannot separate them, and is reported per account. Underpowered if SE(Δb_meas) > 0.1.
3. **S passes E2** if consistent on rules 1 and 2 and P is inconsistent on rule 1; **P passes** on the reverse. Both
   or neither is reported as such.
4. Reported: the in-scan forecasts (6 seeds) at 100 steps, and the movement-matching forecast.

## E1: forecast the optimum slope before fitting (prenorm, 400 steps; `scan.py OUT e1`)

L ∈ {4, 8, 16, 32}, seeds 30–35 (6, fresh), k grid −3…+1 at every L, grown as in E2. `analyze.py` computes the
forecasts from the scan's probes (k_S, k_P per seed and L, anchor k_ref = −1) before the optima.

Frozen expectations: S **+0.59 ± 0.09** (pilot; prior-data account +0.42), P closed form **+0.08**, P movement matching
+0.32 ± 0.16 (pilot). Prior measured: +0.34 ± 0.12.

Rules (b_S, b_P the in-scan forecasts with their seed SEs; b_P = +0.08, SE 0, if movement matching is ill-conditioned
as defined above):
1. **Calibration:** |b_S − b_P| ≥ 0.2 and ≥ 2·√(SE_S² + SE_P²), else "cannot separate".
2. **S passes** if |b_meas − b_S| ≤ 2 SE_c and |b_meas − b_P| > 2 SE_c; **P passes** on the reverse; both or neither
   reported as such.
3. Secondary (share account's own predictions; each pass/fail): (a) d log₂ μ / dk ≤ 0.35 at k_ref for every L;
   (b) the slope of log₂ s at each L's rounded seed-mean optimum is within 2 SE of 0 (uses the optima: consistency, not
   forecast); (c) the horizon-Gram closed form ½ d log Q_T / d log L with ρ_T (full writes, k_ref) gives the measured
   slope within 2 SE_c.

## Nulls and calibration

- E0: the non-gauge control above.
- Seed-half null of every measured slope: split the seeds into two halves (alternating); z = (b₁ − b₂)/√(SE₁² + SE₂²)
  should be |z| ≲ 2. A larger |z| means the SEs are understated, and is reported beside the verdict.
- Calibration of E1 (rule 1) and the decisiveness statement of E2 (rule 1). The prior scan's planted control (δ = −1
  recovered at 13 SE) is the evidence that the vertex-slope estimator can fire; not re-run.

## Engine premise (reported, no verdict)

From E1 at k_ref: the norm-weighted Gram ρ_T = (‖Σ U_l‖² / Σ‖U_l‖² − 1)/(L − 1) of the full and of the accumulated
writes per L, fitted as ρ_T(L) = ρ₀(L/4)^−g, and the factor [L(1 + (L − 1)ρ₀(L/4)^−g)]^−½ over 4 → 32 against the
measured slope.

## Cost

E0 minutes; E2 ≈ 2.5 CPU-h; E1 ≈ 4 CPU-h; 4 single-threaded workers.
