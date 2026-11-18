# Engine vs μP width drift on the GDN / KDA hybrids: ablation (2026-11-18)

Validation only; no engine change. Base: `research/transfer_compare` (harness, grids, seeds 0–2; its logged engine and
μP hybrid runs are this study's endpoints, reproduced bitwise) and `research/engine_mup_offset` (the dense ablation).
Predictions: `PREREGISTRATION.md` (committed before any ablation run).

## Answer

**Not resolved, and no engine bug.** On the hybrids, 3 seeds do not resolve drift differences much below about 0.6
octave. The engine − μP gap is −1.1 octave on GDN and −0.64 / −0.23 on KDA (128 / 256), with width-64 proxies at
6 seeds.
- **GDN.** The gap rests on the engine's GDN width-64 proxy, whose loss is flat over one octave: 0.2561 / 0.2548 /
  0.2551 nats at 2⁻⁸·⁵ / 2⁻⁸ / 2⁻⁷·⁵ (6 seeds). Its optimum is anywhere in [−8.5, −7.5]. Every swap of a disjoint
  parameter set (conv taps, delta-mixer projections, embedding, shared matrices) removes the excess (Δ drift
  +0.4 to +1.0). Removing it was the only thing these swaps had in common, which is what an outlying endpoint does,
  not what a single source does.
- **KDA.** The gap is within the noise. μP's own drift jumps by −0.66 octave between 128 and 256, the largest jump
  of any configuration.

Three things show no rule is implicated:
- Every init and lr width exponent is equal in the two arms, including every delta-mixer group
  (`coefficients.py`), so no exponent difference exists that could make the arms' drift grow differently with width.
- No swap changes the drift's 128 → 256 growth by more than 0.3 octave on both hybrids. An exponent error would.
- ε is inert, and the delta-mixer ε rules follow their stated derivation (below).

The largest single lever is an O(1) constant, the delta-mixer conv-tap std (0.5 engine, 0.02 μP). It moves the proxy
optimum by −1.4 (GDN) and −0.95 (KDA) octave. It is the only single swap that leaves a flat, well-resolved drift on
both hybrids (−0.04 / −0.05 and +0.14 / +0.12). Its effect on the drift is consistent with the `delta` group on GDN
but not on KDA, so it is a candidate, not an attribution.

## New finding: the hybrids amplify negligible perturbations

`determinism.py` (GDN 128, 2⁻⁸·⁵, seed 0):

```
rerun 0.22258076713930874 logged 0.222581 (eps variant 0.219950)
nudge 0.21915016220461636 logged 0.222581 (eps variant 0.219950)
```

Runs reproduce exactly. Scaling every ε by (1 + 1e-6), far below anything that can act (gradient / ε ≥ 9e3),
moves the excess CE by −3.4e-3 nats. The paired eps runs show the same effect: ±(0.3–4.4)e-3 with mean
+0.5e-3 (GDN) and −0.4e-3 (KDA). It is zero at width 64, where the ε rule evaluates to 1e-8. On dense the same swap
moved runs by ≤ 1.3e-5. So every hybrid run at 128 / 256 carries chaotic noise of about 2–3e-3 (GDN) and 1e-3 (KDA)
nats. That is the loss difference between neighbouring grid points near the optimum (curvature 0.01–0.035
nats/oct²). This, not seed count alone, limits resolution here.

## Every difference between the arms

| item | parameters | engine | μP |
|---|---|---|---|
| eps_shared | everything outside the delta mixers | 1e-8 × n⁻¹ (out n⁰) | 1e-8 |
| eps_delta | every delta-mixer parameter | 1e-8 × n⁻¹; KDA f_down n^-½, f_up n^-3/2 | 1e-8 |
| conv | delta-mixer q/k/v_conv (heads, 16, 4) | std 0.49–0.53 (module's randn/√4) | 0.02 |
| delta_proj | delta-mixer wq wk wv wo g_proj b_proj, GDN a_proj, KDA f_down f_up | 0.071–0.073; KDA f_up 0.142 | 0.02 |
| tok | embedding | 0.993 | 0.02 |
| shared_proj | attention-block and MLP matrices, unembedding | 0.072; w2 0.043 | 0.02 |

lr is equal everywhere, and so are the init width exponents. Neither arm has a multiplier. The engine has no depth
factor on the hybrids, because depth is held at trace. `check.py`:

```
gdn 64: engine vs engine: tensors equal True, lr and eps equal True
gdn 64: all vs mup: tensors equal True, lr and eps equal True
gdn 256: engine vs engine: tensors equal True, lr and eps equal True
gdn 256: all vs mup: tensors equal True, lr and eps equal True
kda 64: engine vs engine: tensors equal True, lr and eps equal True
kda 64: all vs mup: tensors equal True, lr and eps equal True
kda 256: engine vs engine: tensors equal True, lr and eps equal True
kda 256: all vs mup: tensors equal True, lr and eps equal True
engine gdn 64 2^-8.5 seed 0: 0.24445090340029507 vs logged engine 0.24445090340029507: bitwise
all kda 64 2^-9.5 seed 0: 0.2323533062781027 vs logged mup 0.2323533062781027: bitwise
```

**The quoted hybrid drift mixes two effects.** transfer_compare's −0.28 to −0.54 is measured from the **dense** 64
proxy. It adds an architecture shift at width 64 to the width drift inside the hybrid. In the engine arm that shift
also contains the dense-only depth factor: on dense, swapping it out moved the proxy by −0.65. This study measures the
width drift from each hybrid's own width-64 proxy. The dense-proxied drift is a column below.

## Results (`logs/analysis.md`, `logs/summary.json`, raw runs `logs/runs.jsonl`)

Each variant is the engine arm with the named items set to μP's values. Each is tuned at its hybrid's width 64 and
then transferred.
- **Optimum:** a 3-point parabola, transfer_compare's estimator.
- **[68%]:** over all 27 joint seed resamples. σ̂ is the curvature-predicted σ, 0.25·SE(L₋ − L₊)/(L₋ + L₊ − 2L₀).
- **Δ drift:** taken against the engine; its σ̂ combines the four optima's σ̂.
- **Parabola regret:** what the target's parabola predicts at the variant's own unrounded proxy optimum.

| arch | variant | proxy opt [68%] (σ̂) | width | target opt (σ̂) | width drift [68%] | Δ drift vs engine [68%] (σ̂) | dense-proxied drift | parabola regret at proxy opt | curvature |
|---|---|---|---|---|---|---|---|---|---|
| gdn | engine | -7.61 [-8.44, -7.51] (0.11) | 128 | -8.57 (0.05) | -0.97 [-1.04, -0.56] | +0.00 [+0.00, +0.00] (0.17) | -0.37 | 0.0127 | 0.0136 |
| gdn | engine | -7.61 [-8.44, -7.51] (0.11) | 256 | -8.55 (0.06) | -0.94 [-1.01, -0.49] | +0.00 [+0.00, +0.00] (0.18) | -0.35 | 0.0207 | 0.0234 |
| gdn | delta | -9.37 [-9.44, -9.20] (0.04) | 128 | -9.40 (0.07) | -0.03 [-0.19, +0.12] | +0.94 [+0.47, +1.05] (0.15) | -1.20 | 0.0000 | 0.0164 |
| gdn | delta | -9.37 [-9.44, -9.20] (0.04) | 256 | -9.57 (0.09) | -0.20 [-0.46, -0.04] | +0.74 [+0.03, +0.78] (0.16) | -1.37 | 0.0007 | 0.0177 |
| gdn | conv | -9.01 [-9.08, -8.98] (0.05) | 128 | -9.05 (0.02) | -0.04 [-0.07, -0.02] | +0.92 [+0.48, +1.00] (0.13) | -0.85 | 0.0000 | 0.0198 |
| gdn | conv | -9.01 [-9.08, -8.98] (0.05) | 256 | -9.06 (0.05) | -0.05 [-0.15, +0.05] | +0.90 [+0.44, +1.07] (0.15) | -0.86 | 0.0001 | 0.0291 |
| gdn | shared | -8.49 [-8.53, -8.29] (0.08) | 128 | -8.48 (0.05) | +0.01 [-0.23, +0.09] | +0.98 [+0.33, +1.12] (0.15) | +0.89 | 0.0000 | 0.0344 |
| gdn | shared | -8.49 [-8.53, -8.29] (0.08) | 256 | -8.40 (0.08) | +0.09 [-0.33, +0.11] | +1.03 [+0.12, +1.11] (0.17) | +0.97 | 0.0001 | 0.0145 |
| gdn | tok | -8.30 [-8.32, -8.29] (0.05) | 128 | -8.62 (0.09) | -0.32 [-0.35, -0.27] | +0.64 [+0.24, +0.68] (0.16) | +0.18 | 0.0034 | 0.0330 |
| gdn | tok | -8.30 [-8.32, -8.29] (0.05) | 256 | -8.85 (0.01) | -0.55 [-0.57, -0.52] | +0.39 [-0.08, +0.48] (0.14) | -0.05 | 0.0114 | 0.0377 |
| gdn | shared_proj | -8.05 [-8.15, -7.50] (0.24) | 128 | -8.27 (0.09) | -0.22 [-0.64, +0.05] | +0.74 [-0.27, +1.03] (0.29) | n/a | 0.0009 | 0.0182 |
| gdn | shared_proj | -8.05 [-8.15, -7.50] (0.24) | 256 | -8.27 (0.06) | -0.23 [-0.80, -0.10] | +0.71 [-0.13, +0.97] (0.28) | n/a | 0.0010 | 0.0198 |
| gdn | all | -9.80 [-9.87, -9.70] (0.06) | 128 | -9.18 (0.09) | +0.62 [+0.26, +0.81] | +1.58 [+1.21, +1.58] (0.16) | +0.28 | 0.0103 | 0.0270 |
| gdn | all | -9.80 [-9.87, -9.70] (0.06) | 256 | -9.18 (0.08) | +0.62 [+0.41, +0.78] | +1.56 [+1.11, +1.56] (0.16) | +0.28 | 0.0067 | 0.0176 |
| kda | engine | -8.25 [-8.38, -8.16] (0.03) | 128 | -8.48 (0.05) | -0.23 [-0.30, -0.16] | +0.00 [+0.00, +0.00] (0.09) | -0.28 | 0.0010 | 0.0181 |
| kda | engine | -8.25 [-8.38, -8.16] (0.03) | 256 | -8.73 (0.02) | -0.49 [-0.62, -0.46] | +0.00 [+0.00, +0.00] (0.05) | -0.53 | 0.0025 | 0.0107 |
| kda | delta | -9.21 [-9.29, -9.13] (0.06) | 128 | -9.75 (0.11) | -0.54 [-0.87, -0.36] | -0.31 [-0.57, -0.23] (0.14) | -1.55 | 0.0019 | 0.0067 |
| kda | delta | -9.21 [-9.29, -9.13] (0.06) | 256 | -9.59 (0.05) | -0.38 [-0.51, -0.24] | +0.10 [-0.04, +0.38] (0.09) | -1.39 | 0.0024 | 0.0160 |
| kda | conv | -9.20 [-9.29, -9.08] (0.13) | 128 | -9.06 (0.10) | +0.14 [+0.04, +0.23] | +0.37 [+0.20, +0.53] (0.17) | -0.86 | 0.0005 | 0.0267 |
| kda | conv | -9.20 [-9.29, -9.08] (0.13) | 256 | -9.08 (0.09) | +0.12 [+0.10, +0.28] | +0.60 [+0.55, +0.90] (0.16) | -0.88 | 0.0002 | 0.0146 |
| kda | shared | -8.34 [-8.40, -8.28] (0.07) | 128 | -8.30 (0.05) | +0.04 [+0.00, +0.25] | +0.27 [+0.20, +0.56] (0.11) | +1.07 | 0.0000 | 0.0249 |
| kda | shared | -8.34 [-8.40, -8.28] (0.07) | 256 | -8.47 (0.06) | -0.13 [-0.22, -0.06] | +0.36 [+0.21, +0.62] (0.10) | +0.90 | 0.0004 | 0.0276 |
| kda | tok | -8.63 [-8.69, -8.50] (0.13) | 128 | -8.48 (0.10) | +0.16 [+0.07, +0.16] | +0.39 [+0.24, +0.41] (0.18) | +0.32 | 0.0005 | 0.0204 |
| kda | tok | -8.63 [-8.69, -8.50] (0.13) | 256 | -8.80 (0.12) | -0.17 [-0.27, -0.08] | +0.32 [+0.20, +0.62] (0.18) | -0.00 | 0.0004 | 0.0155 |
| kda | shared_proj | -8.03 [-8.34, -7.50] (0.77) | 128 | -8.16 (0.08) | -0.13 [-0.61, +0.26] | +0.10 [-0.46, +0.42] (0.78) | n/a | 0.0003 | 0.0176 |
| kda | shared_proj | -8.03 [-8.34, -7.50] (0.77) | 256 | -8.12 (0.13) | -0.09 [-0.51, +0.20] | +0.39 [+0.03, +0.66] (0.79) | n/a | 0.0002 | 0.0181 |
| kda | all | -9.52 [-9.75, -9.47] (0.09) | 128 | -9.16 (0.06) | +0.37 [+0.35, +0.43] | +0.60 [+0.53, +0.72] (0.12) | +0.30 | 0.0021 | 0.0158 |
| kda | all | -9.52 [-9.75, -9.47] (0.09) | 256 | -9.82 (0.04) | -0.30 [-0.32, -0.05] | +0.19 [+0.19, +0.46] (0.10) | -0.36 | 0.0031 | 0.0348 |


### Resolution

## Drift growth 128 → 256 (optimum(256) − optimum(128); the theory and dense predict ~0)

gdn_all -0.00 gdn_conv -0.00 gdn_delta -0.18 gdn_engine +0.03 gdn_shared +0.07 gdn_shared_proj -0.01 gdn_tok -0.23 kda_all -0.66 kda_conv -0.03 kda_delta +0.16 kda_engine -0.25 kda_shared -0.17 kda_shared_proj +0.04 kda_tok -0.32

mean -0.11 ± 0.06 (SE), SD 0.21 over 14 configurations: SD / √2 is an empirical σ of one target optimum

Theory and dense both predict a one-off drift between 64 and 128 and none after it. So the 128 → 256 spread
calibrates the noise:
- **One target optimum:** σ ≈ 0.15 octave, 2–3× the curvature σ̂.
- **One drift:** σ ≈ 0.2.
- **A drift difference between two configurations:** σ ≈ 0.3. 3 seeds therefore resolve, at 2σ, only drift
  differences of about 0.6 octave. Differences of 0.25 are well below that.

The curvature σ̂ is ≥ 0.1 in only 1 of the 12 endpoint cells (P2's wording). It understates the noise: it ignores
the chaotic per-run noise's effect on which grid point is best, and a 3-seed SD is itself poorly estimated.

## Resolution check: width-64 proxy optimum with seeds 0-2, 3-5 and 0-5

| arch | variant | seeds 0-2 (σ̂) | seeds 3-5 (σ̂) | seeds 0-5 (σ̂) | seed means 0-5 |
|---|---|---|---|---|---|
| gdn | engine | -7.61 (0.11) | -8.06 (0.05) | -7.86 (0.56) | -9.0:0.2610 -8.5:0.2561 -8.0:0.2548 -7.5:0.2551 -7.0:0.2664 |
| gdn | all | -9.80 (0.06) | -9.48 (0.05) | -9.57 (0.07) | -10.5:0.2565 -10.0:0.2429 -9.5:0.2391 -9.0:0.2459 -8.5:0.2587 |
| kda | engine | -8.25 (0.03) | -8.18 (0.09) | -8.22 (0.05) | -9.0:0.2675 -8.5:0.2570 -8.0:0.2563 -7.5:0.2672 -7.0:0.2699 |
| kda | all | -9.52 (0.09) | -9.56 (0.07) | -9.54 (0.05) | -10.5:0.2596 -10.0:0.2474 -9.5:0.2425 -9.0:0.2491 -8.5:0.2592 |

eps paired runs: 18, max |ΔCE| 4.37e-03

Runs in this study: 432; CPU time 13.29 h.

Seeds 3–5 move the engine's GDN 64 proxy optimum from −7.61 to −7.86 (6 seeds; seeds 3–5 alone −8.06), and its σ̂
grows to 0.56 octave. μP's moves from −9.80 to −9.57. KDA's are stable (≤ 0.07). With 6-seed proxies the width
drifts are:

| arch | engine 128 / 256 | μP 128 / 256 | engine − μP |
|---|---|---|---|
| GDN | −0.71 / −0.69 | +0.39 / +0.39 | −1.10 / −1.08 |
| KDA | −0.26 / −0.51 | +0.38 / −0.28 | −0.64 / −0.23 |

## Attribution (octaves; Δ against the engine arm)

| arch | swap to μP's value | Δ proxy optimum | Δ drift 128 / 256 (σ̂) | drift 128 / 256 | Δ parabola regret 128 / 256 (nats) |
|---|---|---|---|---|---|
| both | ε (all) | 0 (bitwise at 64) | not measurable: paired runs differ by chaotic noise only (mean ≤ 5e-4 nats) | — | — |
| GDN | conv taps | −1.41 | +0.92 / +0.90 (0.13 / 0.15) | −0.04 / −0.05 | −0.0127 / −0.0206 |
| GDN | delta mixer (conv + proj + ε) | −1.76 | +0.94 / +0.74 (0.15 / 0.16) | −0.03 / −0.20 | −0.0127 / −0.0200 |
| GDN | embedding | −0.70 | +0.64 / +0.39 (0.16 / 0.14) | −0.32 / −0.55 | −0.0093 / −0.0092 |
| GDN | shared matrices | −0.44 | +0.74 / +0.71 (0.29 / 0.28) | −0.22 / −0.23 | −0.0118 / −0.0196 |
| GDN | shared (emb + matrices + ε) | −0.88 | +0.98 / +1.03 (0.15 / 0.17) | +0.01 / +0.09 | −0.0127 / −0.0206 |
| GDN | all (= μP) | −2.19 | +1.58 / +1.56 (0.16 / 0.16) | +0.62 / +0.62 | −0.0024 / −0.0140 |
| KDA | conv taps | −0.95 | +0.37 / +0.60 (0.17 / 0.16) | +0.14 / +0.12 | −0.0005 / −0.0023 |
| KDA | delta mixer | −0.96 | −0.31 / +0.10 (0.14 / 0.09) | −0.54 / −0.38 | +0.0010 / −0.0002 |
| KDA | embedding | −0.39 | +0.39 / +0.32 (0.18 / 0.18) | +0.16 / −0.17 | −0.0005 / −0.0021 |
| KDA | shared matrices | +0.22 | +0.10 / +0.39 (0.78 / 0.79) | −0.13 / −0.09 | −0.0007 / −0.0024 |
| KDA | shared | −0.09 | +0.27 / +0.36 (0.11 / 0.10) | +0.04 / −0.13 | −0.0009 / −0.0021 |
| KDA | all (= μP) | −1.28 | +0.60 / +0.19 (0.12 / 0.10) | +0.37 / −0.30 | +0.0011 / +0.0006 |

Reading:
- **No additivity.** `delta` + `shared` would give +1.92 / +1.77 on GDN against `all`'s +1.58 / +1.56, and −0.04 /
  +0.46 on KDA against +0.60 / +0.19.
- **A common sign.** Almost every swap, of disjoint parameters, moves the drift the same way (+). The engine arm has
  the most negative drift of all 7 configurations on both hybrids. On GDN the 6 non-engine configurations average
  0.00 / −0.05 with SD 0.32, and the engine is −0.97 / −0.94 (−0.71 / −0.69 with a 6-seed proxy).
- **What that pattern means.** An outlying endpoint behaves like this; one bad rule would move the drift only when
  its own item is swapped. On GDN the outlier sits in the flat proxy. On KDA the engine's 256 target is the low draw:
  leave-one-seed-out optima −9.0, −8.64, −8.72; growth −0.25.
- **Regret.** Every variant has a lower parabola regret than the engine on GDN. That is the same flat proxy. On KDA
  the engine's regret at its unrounded proxy, 0.0010 / 0.0025 nats, is below μP's 0.0021 / 0.0031.

## Checks of the delta-mixer rules

- **ε.** At init, gradient / ε ≥ 1.1e4 for every parameter, widths 64–512. After 250 steps it is ≥ 8.8e3
  (`logs/eps_check.txt`). The measured init exponents match the ε rules, including KDA's f_up (−1.53 vs n^-3/2) and
  f_down (−0.53 vs n^-½). Trained, they head to the engine's derived gradient exponents: f_up −0.74 toward n⁻¹,
  f_down −0.08 toward n⁰. The ε stays at the init (onset) exponent below the trained gradient by design. The rule
  records this as the stated assumption "onset eps under the batch law" (`parameterization.py`, ONSET_EPS_SCHEDULE).
  So it follows its stated derivation. At these magnitudes it cannot act.
- **Conv taps.** lr width-independent, init width-independent, ε n⁻¹. All match μP's exponents, and the measured
  gradient exponent at init is −0.99. The conv is depthwise: its fan-in is the 4 taps, which is fixed. What differs is
  the O(1) base std, which the μP gauge takes from the module (README: "base init std is read from the trace's base
  build"). The theory leaves that constant open; it is not a rule.
- **Other delta-mixer groups** (wq wk wv wo g_proj b_proj a_proj, KDA f_down f_up): exponents equal to μP's. Only the
  base std differs.

## Preregistration scored

| prediction | outcome |
|---|---|
| P1 ε null, every paired \|ΔCE\| ≤ 1e-4 | **failed as worded**: up to 4.4e-3. The cause is chaotic amplification (ε × (1 + 1e-6) moves a run 3.4e-3), not ε acting. Means ≤ 5e-4, identical at 64 |
| P2 σ̂ > 0.1 in ≥ half the cells | **failed as worded** (1 / 12): the curvature σ̂ understates. The empirical σ of 0.15 per optimum confirms the substance (0.25-octave differences unresolved) |
| P2 seeds 3–5 move engine GDN 64 by ≥ 0.25 down; gap shrinks ≥ 0.3 | **held** (−0.25), **mixed** (shrinks 0.22 / 0.37) |
| P3 `shared` moves drift ≤ 0.3, proxy down ≥ 0.5 | **failed** on GDN (+0.98 / +1.03; proxy −0.88), **mostly held** on KDA (+0.27 / +0.36; proxy −0.09 fails) |
| P4 conv is the delta-mixer item that matters | **held** for the proxy (conv −1.41 / −0.95 of delta's −1.76 / −0.96) and for GDN's drift. **Failed** for KDA's drift (conv +0.37 / +0.60 vs delta −0.31 / +0.10). `delta_proj` alone was not run |
| P5 no rule wrong | **held**: no swap changes the 128 → 256 growth by > 0.3 on both hybrids, and no resolved gap survives that no swap moves |

## Verdict

**Not resolved; no engine bug.**
- **Not an exponent error.** The arms share every width exponent, and ε is inert.
- **GDN's excess sits in a flat, unresolved engine proxy.** Every swap removes it.
- **KDA's excess is within the noise floor**, which perturbation chaos sets at about 0.6 octave for a 2σ drift
  difference at 3 seeds.
- **Candidate source, not attributed.** The conv-tap std is the largest O(1) lever and the best candidate if part of
  the gap is real (a finite-width effect of an O(1) constant). It is not attributed.
- **Open, unresolved.** Pooled over the 14 configurations, the optimum moves −0.11 ± 0.06 per doubling from 128 to
  256. transfer_compare's GDN 512 also moved both arms by about −0.15 from 256. That would be a slow drift common to
  both arms; it is under 2σ.

## Caveats

- Three seeds per target, six at the width-64 endpoint proxies. Chaotic per-run noise, not seed count alone, sets
  the floor, so more seeds help only as √n. Resolving 0.25 octave would need about 15–20 seeds per cell, or averaging
  over the last part of training.
- `delta_proj`, `eps_delta` / `eps_shared` alone and `delta_init` / `shared_init` were not run, for budget.
- Each variant's dense-proxied drift uses the dense ablation's nearest variant: `shared` → dense `init`, `tok` →
  `init_input`. Dense keeps the engine's depth factor, and the hybrid has none. That column is for continuity only.

## Cost and files

432 ablation runs, 13.3 CPU-hours, plus about 0.6 h for `eps_check.py`, `determinism.py` and `check.py`. 4
single-thread workers.
- `coefficients.py`: every per-parameter coefficient, both arms, widths 64 / 128 / 256.
- `variants.py`: the swaps.
- `check.py`: the bitwise endpoint checks.
- `driver.py`: adaptive sweeps, the paired ε runs (`--paired`) and the extra seeds (`--seeds`).
- `analysis.py`: writes `logs/analysis.md` and `logs/summary.json`.
- `eps_check.py`: gradient against ε.
- `determinism.py`: rerun and perturbation.
