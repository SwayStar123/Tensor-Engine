# Does the stream's embedding : branch makeup set the branch-factor depth exponent?

Pre-registered in `PREREG.md` (commit `0f11ef0`, pushed before any measurement run). Engine: master `9ca8e43`,
unchanged. CPU only, on 4 single-threaded workers. 218 training runs, no divergence:

| part | CPU-hours |
|---|---|
| pilot | 2.9 |
| E0 | 0.35 |
| E2 | 2.8 |
| E1 | 3.3 |
| **total** | **9.4** |

Wall-clock for the runs was ≈ 2.8 h. Reproduce with `scan.py OUT pilot|e2|e1` then `analyze.py OUT pilot|e2|e1`, and
`gauge.py prenorm|attnres`.

## Short answer

| test | prediction | measured | verdict |
|---|---|---|---|
| **E0** gauge swap, float64, ε co-scaled | rel. loss diff ≤ 1e-6 | prenorm 1.6e-13 (train) / 6.9e-15 (val); AttnRes 1.4e-12 / 1.4e-12 | **pass** |
| E0 null: no embedding rescale | ≥ 1e-3 | val 2.0e-2 (prenorm), 7.1e-3 (AttnRes) | **null fires** |
| **E2** level, AttnRes, 100 steps: share (S) | k-slope −0.526 ± 0.087 | **−0.693 ± 0.046** | S consistent (1.7 SE_c) |
| E2 level: per-step (P), closed form | −0.92 | −0.693 ± 0.046 | **P fails (4.9 SE)** |
| E2 horizon change Δb = b(100) − b(400): S | +0.171 ± 0.109 | **+0.071 ± 0.047** | S consistent (0.8 SE_c) |
| E2 horizon change: P | 0 | +0.071 ± 0.047 | P consistent (1.5 SE); this rule does not separate them (as pre-registered) |
| **E2 overall** (rule 3) | | | **S passes, P fails** |
| **E1** prenorm, k-slope forecast before fitting: S | in-scan +0.428 ± 0.062 (pilot +0.59 ± 0.09) | **+0.309 ± 0.184** | S consistent (0.6 SE_c) |
| E1: P (closed form; movement matching ill-conditioned) | +0.08 | +0.309 ± 0.184 | P consistent (1.2 SE_c) |
| **E1 overall** | calibration: separable (0.35 apart, SE 0.06) | | **not decisive: underpowered** (flat pre-norm surfaces; seed-half null z = −2.4) |
| E1 3a: per-step movement saturates, d log₂μ/dk ≤ 0.35 | ≤ 0.35 at every L | +0.08 … +0.15 | **pass** |
| E1 3b: share flat at k\*(L) | slope within 2 SE of 0 | −0.106 ± 0.047 | **fail** |
| E1 3c: horizon-Gram closed form with ρ_T(L) | +0.341 ± 0.012 | +0.309 ± 0.184 | pass (0.2 SE_c; weak at this SE) |

Slopes are of k\* in log₂ L. The exponent is the slope plus the engine's exponent: AttnRes 0, prenorm −1. The
measured exponents are therefore AttnRes **−0.69 ± 0.05** at 100 steps and −0.76 ± 0.01 at 400, and prenorm
**−0.69 ± 0.18**.

**Reading.**
- The gauge premise holds exactly (E0). The scanned factor is the inverse embedding scale.
- On the well-resolved arm (AttnRes), the per-step-coherence closed form misses the short-horizon optimum by 4.9 SE.
  The share forecast is within 1.7 SE_c of it. The horizon moves the optimum's slope in the share account's direction,
  but only by 1.5 SE.
- On pre-norm the in-scan share forecast (+0.43) reproduces the prior data's +0.42. The optimum (+0.31 ± 0.18) cannot
  separate it from per-step's +0.08: the surfaces are too flat at 6 seeds.
- The share account's own consistency check fails: the share is not flat at the rounded optima. Two of its
  operationalisations are also anchor-sensitive (below).
- Net: per-step coherence in its closed form is rejected where the test has power. The depth-free-makeup account is
  supported but not established.

## E0: gauge swap (`gauge.py`)

L = 4, seed 10, 400 steps, λ = 2. Run A has wo/w2 init and lr × 2; run B has the embedding init and lr × ½. Both are
trained in lockstep on the same batches. Columns are relative differences: maximum over the run (train loss), at the
end (val, probe logits), and the stream ratio's deviation from 2 (worst block).

| model | variant | train loss | val | logits | stream ratio |
|---|---|---|---|---|---|
| attnres | float64, eps co-scaled | 1.4e-12 | 1.4e-12 | 6.2e-12 | 2.5e-11 |
| attnres | float64, eps as scanned | 1.7e-05 | 1.9e-05 | 7.5e-05 | 2.9e-04 |
| attnres | float32, eps co-scaled | 3.2e-06 | 2.9e-06 | 1.6e-05 | 5.6e-05 |
| attnres | float32, eps as scanned | 1.6e-05 | 1.8e-05 | 7.0e-05 | 2.8e-04 |
| attnres | control: no embedding rescale (float64) | 4.6e-02 | 7.1e-03 | 2.1e-01 | 8.1e-01 |
| prenorm | float64, eps co-scaled | 1.6e-13 | 6.9e-15 | 6.1e-14 | 1.3e-13 |
| prenorm | float64, eps as scanned | 7.8e-04 | 5.1e-05 | 5.4e-04 | 1.2e-03 |
| prenorm | float32, eps co-scaled | 8.2e-05 | 3.1e-06 | 3.0e-05 | 6.0e-05 |
| prenorm | float32, eps as scanned | 8.5e-04 | 5.4e-05 | 5.6e-04 | 1.2e-03 |
| prenorm | control: no embedding rescale (float64) | 8.2e-02 | 2.0e-02 | 1.8e-01 | 5.7e-01 |

What breaks it:
- **Adam ε not co-scaled**, as the scans ran: ≤ 5e-5 in val. That is 100× below the seed noise (≈ 1e-2).
- **float32 rounding**, amplified over the run: ≤ 3e-6 in val, 8e-5 at the worst train step.
- The norm eps (finfo on the mean square) and `KEY_EPS` are invisible in float64 (≤ 1e-12).
- The referee's list of breakers is complete for these models.

## E2: horizon lever (AttnRes, L = 4 vs 32)

100-step runs: seeds 10–15, a 5-point k grid per L, 60 runs, no grid growth. Per-seed vertices:
- L = 4: +0.58, +1.13, +1.20, +0.78, +0.37, +0.75.
- L = 32: −1.49, −0.96, −1.42, −1.36, −1.19, −1.24.

The 400-step side is the prior scan, seeds 10–12: L = 4 at +1.93, +1.76, +1.78 and L = 32 at −0.42, −0.49, −0.48.

| | 100 steps | 400 steps |
|---|---|---|
| measured slope, val (per-seed mean ± SE) | −0.693 ± 0.046 (pooled OLS −0.693 ± 0.050) | −0.763 ± 0.010 |
| measured slope, test | −0.650 ± 0.054 | −0.744 ± 0.045 |
| S, pilot (frozen) | −0.526 ± 0.087 | −0.697 ± 0.065 |
| S, in-scan (6 seeds, same anchor) | −0.691 ± 0.104 | — |
| S, unweighted write-sum share, in-scan | −0.688 ± 0.016 | (pilot −0.756 ± 0.124) |
| P, closed form (transported ρ) | −0.92 | −0.92 |
| P, movement matching, in-scan | −1.13 ± 0.27 (2 of 6 extrapolated) | (pilot −0.55 ± 0.07) |
| stream-metric per-step Gram / horizon Gram, in-scan | −0.940 ± 0.008 / −0.913 ± 0.020 | (pilot −0.768 / −0.822) |

Seed-half null of the 100-step slope: halves −0.694 and −0.692, z = −0.01.

Caveats, in order of weight:
- **Anchor sensitivity, found post hoc.** The forecasts are anchored at the pre-registered k_ref = +2, the 400-step
  L = 4 optimum. At 100 steps that optimum moved to ≈ +0.8.
  - The primary, read-weighted share forecast depends on the anchor: −0.30, −0.46, −0.69, −0.82 at anchors 0, +1, +2,
    +3 (in-scan).
  - At the anchor nearest the 100-step optimum (+1) it gives −0.46 ± 0.07, which misses the measured −0.69 by 2.8 SE_c.
  - The unweighted write-sum share is anchor-robust (−0.62 … −0.69) and matches throughout.
  - So the AttnRes pass holds for the stream sum of writes. For the composition the final read actually feeds, it
    depends on the anchor.
- P's closed form uses the transported per-step ρ measured on prenorm at 400 steps; AttnRes at 100 steps was never
  measured (referee caveat iv). The stream-metric per-step Gram, measured here on these runs, gives −0.94 and fails
  too. Movement matching is ill-conditioned (anchor elasticity +0.06 ± 0.06) and gives −1.13 ± 0.27.
- The base lr is held at its 400-step L = 4 optimum (2^−8) at 100 steps.

## E1: forecast before fitting (prenorm, 400 steps)

L ∈ {4, 8, 16, 32}, seeds 30–35, k ∈ −3…+1, 120 runs. No grid growth: every seed-mean minimum was interior.

Forecasts (probe statistics only, anchored at k_ref = −1), as seed means of k:

| forecast | L = 4 | L = 8 | L = 16 | L = 32 | slope |
|---|---|---|---|---|---|
| S | −1 | −0.67 | −0.23 | +0.28 | **+0.428 ± 0.062** |
| P (movement matching) | | | | | +0.31 ± 0.20 |

- The S forecast is the same for all three share variants on prenorm: the init writes are negligible.
- P's movement matching is ill-conditioned: its anchor elasticity is +0.084 ± 0.054, under 2 SE. By the
  pre-registered rule, P is judged on its closed form, +0.08.
- The stream-metric per-step Gram gives +0.268 ± 0.009 and the horizon Gram +0.341 ± 0.012.

Measured, seed-mean val per k (± SE):
- L = 4: 2.035, 2.003, **1.996**, 2.011, 2.018 (k = −3…+1; SE ≈ 0.01). Vertex −0.83.
- L = 8: 1.983, 1.939, **1.925**, 1.945, 1.953. Vertex −0.72.
- L = 16: 1.927, 1.874, **1.855**, 1.872, 1.890. Vertex −0.70.
- L = 32: 1.894, 1.840, 1.812, **1.802**, 1.807. Vertex +0.17.

Measured slopes:
- Per-seed vertices give **+0.309 ± 0.184** on val (pooled OLS ± 0.157) and +0.305 ± 0.156 on test.
- The seed-mean-curve slope is +0.302, with a seed-bootstrap SE of 0.199 (95 % interval +0.03 … +0.68).
- 6 of 24 per-seed fits are flagged concave or clamped, the same flat-surface problem as the prior scan.
- The seed-half null gives z = −2.41: per-seed scatter is larger than the SE suggests.
- Adding seeds after seeing this would be optional stopping, so none were added. Separating +0.43 from +0.08 at this
  scatter needs ≈ 16 seeds.

Share account's own checks:
- **3a, pass.** Per-step movement barely responds to the factor: d log₂ μ/dk = +0.08, +0.10, +0.13, +0.15 at
  L = 4…32. This is the predicted saturation: the stream is branch-dominated, with share 4.3 at L = 4.
- **3b, fail.** At the rounded optima (−1, −1, −1, 0), log₂ s slopes −0.106 ± 0.047 per log₂ L. The share is not
  depth-flat at the optimum on the grid's resolution. The optima are rounded to whole octaves, so this is coarse.

## Engine premise

- **Pre-norm (E1, k_ref = −1).** The horizon write coherence (norm-weighted Gram ratio of the blocks' writes,
  pre-final-norm) is ρ_T = 0.072, 0.053, 0.053, 0.043 at L = 4, 8, 16, 32. Full and accumulated writes agree, since
  the init writes are negligible.
  - Fitted as ρ_T = ρ₀(L/4)^−g: ρ₀ = 0.068, g = 0.22.
  - The two-premise factor [L(1 + (L−1)ρ₀(L/4)^−g)]^−½ gives exponent −0.66 (slope +0.34). With constant ρ₀ it gives
    −0.73.
  - Both are within the measured −0.69 ± 0.18 and the prior −0.66 ± 0.12.
  - The depth-free-makeup heuristic gives −0.57 (slope +0.43), also consistent.
  - The transported per-step ρ premise (0.28–0.43) gives −0.92: 1.2 SE off here, 2.2 SE off on the prior scan.
- **AttnRes.** ρ_T at 400 steps (pilot) is 0.096 at L = 4 and 0.126 at L = 32, so g < 0 there. In the stream metric,
  per-step ρ (0.04–0.12 at 400 steps, 0.3–0.4 at 100) is close to ρ_T in every arm. The large per-step coherence the
  per-step account relies on is a property of the logit-transported metric, not of the stream writes.
- **Implication for the engine.** The premise the closed form needs is ρ_T at the tuning horizon (with its depth drift
  g), not the transported per-step ρ. It is horizon-dependent: on AttnRes ρ_T falls from ≈ 0.3 at 100 steps to ≈ 0.1
  at 400.
- **The depth-free-makeup heuristic remains a heuristic:**
  - its exact-share form fails 3b;
  - its read-weighted operationalisation is anchor-sensitive on AttnRes;
  - what survives is the write-sum (Gram) form, which is the engine's [L(1 + (L−1)ρ_T)]^−½ with ρ_T at the horizon.

## Deviations and disclosures

- After the pre-registration commit, a dry run of `analyze.py`'s verdict code on the pilot rows printed vertex slopes
  of the pilot's coarse grids. They were not used, and the frozen predictions were already committed.
- The E1 launcher's chaining command waited on itself (its pgrep matched its own command line). E1 was started by hand
  after E2 finished. No effect on the runs.
- AttnRes reproduces the prior scan to 1e-4 nats, not bit for bit. The E2 400-step side mixes old and new runs at that
  level.

<details><summary>Raw: analyze.py e2 / e1</summary>

```
### e2: attnres, 100 steps, k_ref = +2 (60 runs)

| L | k | seeds | share | share_sum | share_change | move | rho_T full | rho_T change | rho_step | |e| | |de|/|e| |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | +0 | 6 | 10.035 | 4.644 | 4.619 | 0.079 | 0.454 | 0.456 | 0.303 | 180.6 | 0.038 |
| 4 | +1 | 6 | 11.652 | 6.309 | 6.252 | 0.094 | 0.405 | 0.402 | 0.356 | 181.0 | 0.034 |
| 4 | +2 | 6 | 13.170 | 10.772 | 10.641 | 0.108 | 0.292 | 0.279 | 0.346 | 181.3 | 0.032 |
| 4 | +3 | 6 | 17.197 | 22.767 | 22.471 | 0.099 | 0.304 | 0.286 | 0.393 | 181.3 | 0.033 |
| 4 | +4 | 6 | 30.743 | 48.336 | 47.660 | 0.107 | 0.293 | 0.273 | 0.333 | 181.2 | 0.036 |
| 32 | -2 | 6 | 7.646 | 4.439 | 4.423 | 0.084 | 0.308 | 0.304 | 0.348 | 181.4 | 0.034 |
| 32 | -1 | 6 | 9.403 | 6.262 | 6.217 | 0.107 | 0.297 | 0.283 | 0.345 | 181.9 | 0.031 |
| 32 | +0 | 6 | 13.333 | 11.279 | 11.164 | 0.116 | 0.314 | 0.285 | 0.374 | 182.6 | 0.027 |
| 32 | +1 | 6 | 19.476 | 23.806 | 23.567 | 0.131 | 0.302 | 0.264 | 0.352 | 182.8 | 0.026 |
| 32 | +2 | 6 | 39.004 | 56.023 | 55.687 | 0.147 | 0.308 | 0.269 | 0.378 | 182.5 | 0.027 |

forecast slopes of k* in log2 L (probe statistics only):
  share         slope -0.691 ± 0.104  per seed: s10 L4:+2.00 L32:-1.04; s11 L4:+2.00 L32:-0.73; s12 L4:+2.00 L32:+0.94; s13 L4:+2.00 L32:+0.56; s14 L4:+2.00 L32:-0.33; s15 L4:+2.00 L32:+0.16
  share_sum     slope -0.688 ± 0.016  per seed: s10 L4:+2.00 L32:-0.28; s11 L4:+2.00 L32:-0.06; s12 L4:+2.00 L32:-0.04; s13 L4:+2.00 L32:-0.06; s14 L4:+2.00 L32:+0.01; s15 L4:+2.00 L32:+0.05
  share_change  slope -0.690 ± 0.016  per seed: s10 L4:+2.00 L32:-0.29; s11 L4:+2.00 L32:-0.06; s12 L4:+2.00 L32:-0.05; s13 L4:+2.00 L32:-0.06; s14 L4:+2.00 L32:+0.01; s15 L4:+2.00 L32:+0.04
  move          slope -1.131 ± 0.266  per seed: s10 L4:+2.00 L32:-1.50; s11 L4:+2.00 L32:-1.50; s12 L4:+2.00 L32:+1.02; s13 L4:+2.00 L32:-0.04; s14 L4:+2.00 L32:-1.57; s15 L4:+2.00 L32:-4.76  flags L32s13:extrapolated L32s15:extrapolated
  formula per-step Gram        slope -0.940 ± 0.008
  formula horizon Gram         slope -0.913 ± 0.020
  formula share, elasticity 1  slope -0.517 ± 0.071
  elasticity d log2 share/dk at k_ref: L4:+0.280±0.060 L32:+0.987±0.119
  elasticity d log2 share_sum/dk at k_ref: L4:+0.922±0.033 L32:+1.226±0.059
  elasticity d log2 share_change/dk at k_ref: L4:+0.919±0.033 L32:+1.232±0.059
  elasticity d log2 move/dk at k_ref: L4:+0.055±0.063 L32:+0.182±0.135

measured:
  100 steps val: slope -0.693 ± 0.046 (per-seed), pooled OLS -0.693 ± 0.050; exponent -0.693; per seed: s10 L4:+0.58 L32:-1.49; s11 L4:+1.13 L32:-0.96; s12 L4:+1.20 L32:-1.42; s13 L4:+0.78 L32:-1.36; s14 L4:+0.37 L32:-1.19; s15 L4:+0.75 L32:-1.24
  100 steps test: slope -0.650 ± 0.054 (per-seed), pooled OLS -0.650 ± 0.056; exponent -0.650; per seed: s10 L4:+0.49 L32:-1.20; s11 L4:+1.19 L32:-0.87; s12 L4:+1.26 L32:-1.33; s13 L4:+0.84 L32:-1.33; s14 L4:+0.42 L32:-1.14; s15 L4:+0.49 L32:-1.15
  seed-half null (val): halves -0.694, -0.692; z = -0.01

### e2: 400-step side (branch_depth_exponent, seeds 10-12, same depths)

  400 steps val: slope -0.763 ± 0.010 (per-seed), pooled OLS -0.763 ± 0.019; exponent -0.763; per seed: s10 L4:+1.93 L32:-0.42; s11 L4:+1.76 L32:-0.49; s12 L4:+1.78 L32:-0.48
  400 steps test: slope -0.744 ± 0.045 (per-seed), pooled OLS -0.744 ± 0.035; exponent -0.744; per seed: s10 L4:+2.05 L32:-0.40; s11 L4:+1.86 L32:-0.40; s12 L4:+1.74 L32:-0.25

### E2 verdicts

b_meas(100) = -0.693 ± 0.046; b_meas(400) = -0.763 ± 0.010; Δb = +0.071 ± 0.047
rule 1 level: S -0.526: 1.7 SE_c -> consistent; P -0.92: 4.9 SE -> inconsistent
rule 2 horizon: S +0.171 ± 0.109: 0.8 SE_c -> consistent; P 0: 1.5 SE -> consistent
rule 3: S passes; P fails

### e1: prenorm, 400 steps, k_ref = -1 (120 runs)

| L | k | seeds | share | share_sum | share_change | move | rho_T full | rho_T change | rho_step | |e| | |de|/|e| |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | -3 | 6 | 1.784 | 1.784 | 1.784 | 0.104 | 0.042 | 0.042 | 0.044 | 181.6 | 0.303 |
| 4 | -2 | 6 | 2.336 | 2.336 | 2.336 | 0.111 | 0.053 | 0.054 | 0.051 | 184.7 | 0.284 |
| 4 | -1 | 6 | 4.329 | 4.329 | 4.330 | 0.124 | 0.072 | 0.072 | 0.048 | 185.8 | 0.271 |
| 4 | +0 | 6 | 11.617 | 11.617 | 11.617 | 0.124 | 0.078 | 0.078 | 0.072 | 185.4 | 0.260 |
| 4 | +1 | 6 | 21.477 | 21.477 | 21.470 | 0.130 | 0.086 | 0.086 | 0.087 | 185.9 | 0.258 |
| 8 | -3 | 6 | 1.523 | 1.523 | 1.522 | 0.102 | 0.041 | 0.041 | 0.041 | 184.7 | 0.292 |
| 8 | -2 | 6 | 2.017 | 2.017 | 2.016 | 0.110 | 0.048 | 0.048 | 0.041 | 188.3 | 0.272 |
| 8 | -1 | 6 | 3.616 | 3.616 | 3.616 | 0.117 | 0.053 | 0.053 | 0.049 | 191.8 | 0.251 |
| 8 | +0 | 6 | 6.583 | 6.583 | 6.582 | 0.127 | 0.062 | 0.062 | 0.070 | 192.7 | 0.245 |
| 8 | +1 | 6 | 11.846 | 11.846 | 11.843 | 0.133 | 0.077 | 0.077 | 0.082 | 192.0 | 0.246 |
| 16 | -3 | 6 | 1.399 | 1.399 | 1.399 | 0.104 | 0.040 | 0.040 | 0.069 | 184.1 | 0.287 |
| 16 | -2 | 6 | 1.859 | 1.859 | 1.859 | 0.111 | 0.054 | 0.054 | 0.059 | 187.6 | 0.265 |
| 16 | -1 | 6 | 2.702 | 2.702 | 2.701 | 0.122 | 0.053 | 0.053 | 0.061 | 192.1 | 0.240 |
| 16 | +0 | 6 | 4.762 | 4.762 | 4.761 | 0.132 | 0.056 | 0.056 | 0.064 | 194.9 | 0.214 |
| 16 | +1 | 6 | 8.371 | 8.371 | 8.367 | 0.147 | 0.061 | 0.061 | 0.064 | 195.2 | 0.204 |
| 32 | -3 | 6 | 1.270 | 1.270 | 1.270 | 0.095 | 0.043 | 0.043 | 0.067 | 176.3 | 0.292 |
| 32 | -2 | 6 | 1.595 | 1.595 | 1.595 | 0.106 | 0.043 | 0.043 | 0.062 | 179.4 | 0.272 |
| 32 | -1 | 6 | 2.252 | 2.252 | 2.251 | 0.116 | 0.043 | 0.043 | 0.063 | 183.4 | 0.249 |
| 32 | +0 | 6 | 3.588 | 3.588 | 3.586 | 0.129 | 0.040 | 0.040 | 0.058 | 187.3 | 0.226 |
| 32 | +1 | 6 | 5.995 | 5.995 | 5.992 | 0.140 | 0.044 | 0.044 | 0.063 | 189.5 | 0.208 |

forecast slopes of k* in log2 L (probe statistics only):
  share         slope +0.428 ± 0.062  per seed: s30 L4:-1.00 L8:-1.52 L16:-0.48 L32:-0.12; s31 L4:-1.00 L8:-0.60 L16:-0.52 L32:+0.18; s32 L4:-1.00 L8:-0.48 L16:-0.11 L32:+0.41; s33 L4:-1.00 L8:+0.16 L16:+0.64 L32:+1.24; s34 L4:-1.00 L8:-1.09 L16:-0.51 L32:-0.18; s35 L4:-1.00 L8:-0.47 L16:-0.37 L32:+0.14  flags L32s33:extrapolated
  share_sum     slope +0.428 ± 0.062  per seed: s30 L4:-1.00 L8:-1.52 L16:-0.48 L32:-0.12; s31 L4:-1.00 L8:-0.60 L16:-0.52 L32:+0.18; s32 L4:-1.00 L8:-0.48 L16:-0.11 L32:+0.41; s33 L4:-1.00 L8:+0.16 L16:+0.64 L32:+1.24; s34 L4:-1.00 L8:-1.09 L16:-0.51 L32:-0.18; s35 L4:-1.00 L8:-0.47 L16:-0.37 L32:+0.14  flags L32s33:extrapolated
  share_change  slope +0.428 ± 0.062  per seed: s30 L4:-1.00 L8:-1.52 L16:-0.47 L32:-0.12; s31 L4:-1.00 L8:-0.60 L16:-0.52 L32:+0.19; s32 L4:-1.00 L8:-0.49 L16:-0.11 L32:+0.41; s33 L4:-1.00 L8:+0.16 L16:+0.64 L32:+1.24; s34 L4:-1.00 L8:-1.09 L16:-0.50 L32:-0.17; s35 L4:-1.00 L8:-0.47 L16:-0.37 L32:+0.14  flags L32s33:extrapolated
  move          slope +0.306 ± 0.200  per seed: s30 L4:-1.00 L8:+0.61 L16:+0.35 L32:+0.52; s31 L4:-1.00 L8:-1.15 L16:-0.64 L32:+0.03; s32 L4:-1.00 L8:+2.94 L16:-0.06 L32:+3.87; s33 L4:-1.00 L8:-2.16 L16:-3.63 L32:-1.46; s34 L4:-1.00 L8:-0.32 L16:-0.58 L32:-0.80; s35 L4:-1.00 L8:-1.27 L16:-1.55 L32:-0.46  flags L8s32:extrapolated L32s32:extrapolated L16s33:extrapolated
  formula per-step Gram        slope +0.268 ± 0.009
  formula horizon Gram         slope +0.341 ± 0.012
  formula share, elasticity 1  slope +0.307 ± 0.048
  elasticity d log2 share/dk at k_ref: L4:+1.113±0.091 L8:+0.836±0.075 L16:+0.677±0.029 L32:+0.584±0.021
  elasticity d log2 share_sum/dk at k_ref: L4:+1.113±0.091 L8:+0.836±0.075 L16:+0.677±0.029 L32:+0.584±0.021
  elasticity d log2 share_change/dk at k_ref: L4:+1.113±0.091 L8:+0.836±0.075 L16:+0.677±0.029 L32:+0.583±0.021
  elasticity d log2 move/dk at k_ref: L4:+0.084±0.054 L8:+0.101±0.015 L16:+0.126±0.030 L32:+0.146±0.026

measured:
  400 steps val: slope +0.309 ± 0.184 (per-seed), pooled OLS +0.309 ± 0.157; exponent -0.691; per seed: s30 L4:-0.66 L8:+1.00 L16:-0.48 L32:+1.00; s31 L4:-1.39 L8:+1.00 L16:-0.94 L32:+1.00; s32 L4:-0.72 L8:-0.94 L16:-0.98 L32:-0.60; s33 L4:-2.04 L8:-0.87 L16:-0.67 L32:+0.93; s34 L4:+1.00 L8:-1.14 L16:-0.65 L32:-0.52; s35 L4:-0.42 L8:-0.67 L16:-0.49 L32:+1.00  flags L8s30:concave L32s30:concave L8s31:concave L32s31:concave L4s34:concave L32s35:clamped
  400 steps test: slope +0.305 ± 0.156 (per-seed), pooled OLS +0.305 ± 0.155; exponent -0.695; per seed: s30 L4:-0.57 L8:+1.00 L16:-0.34 L32:+1.00; s31 L4:-1.36 L8:+1.00 L16:-0.88 L32:+1.00; s32 L4:-0.72 L8:-0.94 L16:-0.96 L32:-0.47; s33 L4:-1.79 L8:-1.27 L16:-0.53 L32:+0.69; s34 L4:+1.00 L8:-1.51 L16:-0.62 L32:-0.29; s35 L4:-0.19 L8:-0.62 L16:-0.42 L32:+1.00  flags L8s30:concave L32s30:clamped L8s31:concave L32s31:clamped L4s34:concave L32s35:concave
  seed-half null (val): halves -0.008, +0.627; z = -2.41

### E1 verdicts

S forecast +0.428 ± 0.062; P forecast +0.080 ± 0.000 [closed form (movement ill-conditioned: anchor elasticity +0.084 ± 0.054)]; measured +0.309 ± 0.184
rule 1 calibration: |b_S - b_P| = 0.348 (combined SE 0.062) -> separable
rule 2: |b_meas - b_S| = 0.119 (0.6 SE_c), |b_meas - b_P| = 0.229 (1.2 SE_c) -> S consistent, not decisive; P consistent, not decisive
3a d log2 move/dk <= 0.35 at k_ref: L4:+0.084±0.054 L8:+0.101±0.015 L16:+0.126±0.030 L32:+0.146±0.026 -> pass
3b slope of log2 share at k*(L) {4: -1, 8: -1, 16: -1, 32: 0}: -0.106 ± 0.047 -> fail
3b slope of log2 move at k*(L) {4: -1, 8: -1, 16: -1, 32: 0}: +0.025 ± 0.027 (reported)
3c horizon-Gram closed form +0.341 ± 0.012 vs measured -> pass (0.2 SE_c)

engine premise (k_ref):
  writes_full: rho_T L4:0.072 L8:0.053 L16:0.053 L32:0.043; rho_0 = 0.068, g = +0.222; closed-form slope +0.341 (constant rho_0 = rho_T(4): +0.265)
  writes_change: rho_T L4:0.072 L8:0.053 L16:0.053 L32:0.043; rho_0 = 0.069, g = +0.224; closed-form slope +0.341 (constant rho_0 = rho_T(4): +0.265)
```

</details>
