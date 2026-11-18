# Why does the engine pay more width-transfer regret than μP on dense? (2026-11-18)

Validation only; no engine change. Base: `research/transfer_compare` (its harness, grids, seeds 0–2 and analysis), dense,
widths 64 → 128 → 256. Predictions: `PREREGISTRATION.md` (committed before any ablation run).

## Answer

**No engine rule is wrong, and on dense the engine's offset is not larger than μP's.** The engine's optimum drifts
less than μP's (−0.23 / −0.25 vs −0.40 / −0.39 octave). Its larger regret comes from the half-octave grid rounding of
its transferred lr: it was tuned to −8.0 against a proxy optimum of −8.20, so the rounding (+0.20) lands in the
drift's direction, while μP's rounding (−0.04) lands against its drift. Taken at the proxy's own optimum, without
rounding, the engine's parabola-predicted regret is 0.0009 / 0.0010 nats against μP's 0.0030 / 0.0020.

Every configuration between the two arms (7 ablations, 339 runs) shows the same one-off 64 → 128 drift of
−0.14 to −0.30 octave, which grows by at most 0.19 octave to 256. That is a finite-width offset shared by every
configuration. The differences between the arms are O(1) constants:
- they move the **proxy optimum** by up to 1.26 octaves (depth factor −0.65, embedding init −0.60);
- they move the **drift** by ≤ 0.25 octave, which is comparable to its bootstrap resolution.

μP's own drift of −0.40 rests on a poorly conditioned proxy. At width 64 its loss is within 0.005 nats of the best
across four grid points spanning 2 octaves, and 14% of seed bootstraps put its optimum more than 0.5 octave from the
median.

## Every difference between the arms (`check.py`)

Neither arm has multipliers or free factors, their betas are equal, and every width exponent is equal. Swapping
exactly the five items below turns the engine arm into the μP arm **bitwise** (init tensors, lr and ε at widths 64
and 256). `variants.build("engine", …)` reproduces a logged engine run bitwise (dense 64, 2⁻⁸, seed 0:
0.2625545029486349).

| item | engine (dense, L = 4) | μP |
|---|---|---|
| ε | 1e-8 × rule: n⁻¹ on tok and on residual outputs (wo, w2); L⁻¹ n⁻¹ on in-projections (wq wk wv w1 w3) and block norm gains; n⁻¹ on the final norm gain; 1 on out | 1e-8 |
| depth factor | L⁻¹ on residual-output (wo, w2) init std and lr | none |
| base std, input (tok) | 0.99: nn.Embedding's N(0, 1), read at trace | 0.02 |
| base std, hidden | the module default 1/√(3 fan_in): 0.072; w2 0.043 | 0.02 |
| base std, output | 0.072 | 0.02 |

## Ablation results (`logs/analysis.md`; raw runs in `logs/runs.jsonl`)

Each variant is the engine arm with the named items swapped to μP's values, tuned on dense 64 and transferred with
transfer_compare's protocol. `engine` and `all` (= μP) are transfer_compare's logged runs. Optima are parabola fits
with 68% bootstrap intervals. Drift = target optimum − proxy optimum; shift = transferred − target optimum.
"Parabola regret" is what the target's parabola predicts at the proxy optimum, so it carries no grid rounding.

```
| variant | proxy grid best | proxy optimum [68%] | proxy CE | width | target optimum [68%] | drift | shift | regret vs own best (mean ± SE [min, max]) | parabola regret at proxy optimum | curvature (nats/oct²) |
| engine | -8.0 | -8.20 [-8.31, -8.10] | 0.2588 | 128 | -8.43 [-8.48, -8.38] | -0.23 | +0.43 | +0.0030 ± 0.0013 [+0.0009, +0.0053] | 0.0009 | 0.0172 |
| engine | -8.0 | -8.20 [-8.31, -8.10] | 0.2588 | 256 | -8.45 [-8.47, -8.42] | -0.25 | +0.45 | +0.0031 ± 0.0012 [+0.0008, +0.0046] | 0.0010 | 0.0154 |
| eps | -8.0 | -8.20 [-8.31, -8.10] | 0.2588 | 128 | -8.43 [-8.48, -8.37] | -0.23 | +0.43 | +0.0030 ± 0.0013 [+0.0009, +0.0053] | 0.0009 | 0.0172 |
| eps | -8.0 | -8.20 [-8.31, -8.10] | 0.2588 | 256 | -8.45 [-8.47, -8.42] | -0.25 | +0.45 | +0.0031 ± 0.0012 [+0.0008, +0.0046] | 0.0010 | 0.0154 |
| depth | -9.0 | -8.85 [-8.91, -8.78] | 0.2657 | 128 | -9.00 [-9.06, -8.93] | -0.14 | -0.00 | +0.0000 ± 0.0000 [+0.0000, +0.0000] | 0.0004 | 0.0192 |
| depth | -9.0 | -8.85 [-8.91, -8.78] | 0.2657 | 256 | -9.09 [-9.14, -9.04] | -0.24 | +0.09 | +0.0000 ± 0.0000 [+0.0000, +0.0000] | 0.0008 | 0.0141 |
| init_input | -9.0 | -8.80 [-8.84, -8.71] | 0.2669 | 128 | -9.10 [-9.12, -9.09] | -0.30 | +0.10 | +0.0000 ± 0.0000 [+0.0000, +0.0000] | 0.0012 | 0.0130 |
| init_input | -9.0 | -8.80 [-8.84, -8.71] | 0.2669 | 256 | -9.29 [-9.38, -9.19] | -0.49 | +0.29 | +0.0006 ± 0.0013 [-0.0008, +0.0032] | 0.0036 | 0.0149 |
| init_output | -8.0 | -8.11 [-8.13, -8.09] | 0.2574 | 128 | -8.35 [-8.37, -8.34] | -0.24 | +0.35 | +0.0018 ± 0.0004 [+0.0010, +0.0024] | 0.0011 | 0.0180 |
| init_output | -8.0 | -8.11 [-8.13, -8.09] | 0.2574 | 256 | -8.41 [-8.46, -8.32] | -0.30 | +0.41 | +0.0026 ± 0.0016 [-0.0006, +0.0042] | 0.0015 | 0.0164 |
| init_hidden | -8.0 | -8.15 [-8.21, -8.10] | 0.2559 | 128 | -8.34 [-8.38, -8.27] | -0.19 | +0.34 | +0.0013 ± 0.0012 [-0.0003, +0.0036] | 0.0005 | 0.0144 |
| init_hidden | -8.0 | -8.15 [-8.21, -8.10] | 0.2559 | 256 | -8.44 [-8.46, -8.40] | -0.28 | +0.44 | +0.0026 ± 0.0007 [+0.0011, +0.0033] | 0.0011 | 0.0138 |
| init | -9.5 | -9.37 [-9.40, -9.29] | 0.2590 | 128 | -9.57 [-9.64, -9.51] | -0.20 | +0.07 | +0.0000 ± 0.0000 [+0.0000, +0.0000] | 0.0003 | 0.0085 |
| init | -9.5 | -9.37 [-9.40, -9.29] | 0.2590 | 256 | -9.61 [-9.66, -9.57] | -0.25 | +0.11 | +0.0000 ± 0.0000 [+0.0000, +0.0000] | 0.0007 | 0.0121 |
| init_depth | -8.5 | -8.70 [-9.00, -7.59] | 0.2900 | 128 | -9.86 [-9.90, -9.81] | -1.16 | +1.36 | +0.0125 ± 0.0032 [+0.0063, +0.0170] | 0.0251 | 0.0187 |
| init_depth | -8.5 | -8.70 [-9.00, -7.59] | 0.2900 | 256 | -9.84 [-9.93, -9.78] | -1.15 | +1.34 | +0.0122 ± 0.0013 [+0.0096, +0.0140] | 0.0174 | 0.0133 |
| all | -9.5 | -9.46 [-9.54, -9.29] | 0.2866 | 128 | -9.86 [-9.90, -9.81] | -0.40 | +0.36 | +0.0020 ± 0.0013 [-0.0004, +0.0039] | 0.0030 | 0.0187 |
| all | -9.5 | -9.46 [-9.54, -9.29] | 0.2866 | 256 | -9.84 [-9.93, -9.78] | -0.39 | +0.34 | +0.0012 ± 0.0011 [-0.0008, +0.0028] | 0.0020 | 0.0133 |
```

`init_depth` was added post hoc (not preregistered). At width 64 every rule evaluates to 1, so its coefficients there
are μP's: its runs at 2⁻⁹ equal the logged μP runs bitwise, and at 128 and 256 its optima match μP's to the printed
digits. It is the same configuration as `all`, yet its proxy sweep stopped at a different local minimum (−8.5
instead of −9.5). `proxy_conditioning.py` merges the two grids at width 64:

```
engine | seed means: -10.0:0.3354 -9.5:0.2909 -9.0:0.2689 -8.5:0.2597 -8.0:0.2588 -7.5:0.2664
  optimum -8.20, bootstrap 16/50/84% [-8.31 -8.2  -8.1 ], P(|opt - median| > 0.5) 0.00, lr range within 0.005 nats of best: [-8.5, -8.0]
μP config (all + init_depth) | seed means: -10.5:0.2948 -10.0:0.2920 -9.5:0.2866 -9.0:0.2904 -8.5:0.2900 -8.0:0.2935 -7.5:0.2914 -7.0:0.2982
  optimum -9.46, bootstrap 16/50/84% [-9.54 -9.46 -9.32], P(|opt - median| > 0.5) 0.14, lr range within 0.005 nats of best: [-9.5, -9.0, -8.5, -7.5]
```

So μP's small dense regret is partly luck. Its proxy is nearly flat over 3 octaves, and the sweep that happened to
start at −9.0 found the minimum that transfers well. The engine's proxy is sharp and well resolved.

## Attribution (octaves; Δ against the engine arm)

| swap to μP's value | Δ proxy optimum | Δ drift 128 / 256 | Δ parabola regret 128 / 256 (nats) |
|---|---|---|---|
| ε | 0.00 (42 paired runs, max \|ΔCE\| 1.3e-5) | 0.00 / 0.00 | 0 / 0 |
| depth factor (L⁻¹ on wo, w2) | −0.65 | +0.09 / +0.01 | −0.0005 / −0.0002 |
| input init (tok σ 0.99 → 0.02) | −0.60 | −0.07 / −0.24 | +0.0003 / +0.0026 |
| output init (σ 0.072 → 0.02) | +0.09 | −0.01 / −0.05 | +0.0002 / +0.0005 |
| hidden init (σ 0.072 → 0.02) | +0.05 | +0.04 / −0.03 | −0.0004 / +0.0001 |
| all init | −1.17 | +0.03 / 0.00 | −0.0006 / −0.0003 |
| all (= μP) | −1.26 (poorly conditioned) | −0.17 / −0.14 | +0.0021 / +0.0010 |

The regret gap the question starts from is +0.0010 / +0.0019 nats (engine minus μP, regret vs own best). None of the
items above produces it. It comes from rounding: the engine's shift is +0.43 = 0.20 rounding + 0.23 drift, and
μP's is +0.36 = −0.04 rounding + 0.40 drift. Regret ≈ curvature × shift² reproduces both numbers
(0.0172 × 0.43² = 0.0032 and 0.0187 × 0.36² = 0.0024).

## Checks of the rules (the brief's step 2)

- **ε.** Null, as predicted: at init, gradient RMS / ε is ≥ 6e4 for every engine parameter at widths 64 and 256.
  The rule is right in the limit and does its job: the engine's grad/ε ratio is width-constant per parameter (for
  example out 8e5 / 8e5 and w1 5e4 / 5e4 at 64 / 256), while μP's falls with width (μP mlp_norm 3e4 → 6e3).
  It matches CompleteP α = 1 (`docs/papers/completep.md`, Table 1 rows 76–77, after the Complete(d)P correction)
  once the branch multiplier L⁻¹ is absorbed into W2. That absorption is MultiplierFree's gauge, with η′ = mη and
  ε′ = ε/m: residual-block ε goes to n⁻¹ on W2 and L⁻¹ n⁻¹ on the in-projections, and the unembedding ε goes to n⁰
  (the paper's "unemb. fwd" n⁻¹ multiplier is moved into the weight).
- **Depth factor.** It is the same CompleteP α = 1 rule, absorbed the same way. The residual-output init and lr carry
  L⁻¹ and the in-projection lr carries L^(α−1) = 1. It is a width-independent constant here, and swapping it moves the
  proxy optimum, not the drift (+0.09 / +0.01).
- **Init constants.** In the gauge transfer_compare used (`MultiplierFree`, the TP5-Table-3 μP gauge), the engine
  by design takes the O(1) base stds from the module's own init, read once at trace (README "base init std is read
  from the trace's base build"). That is PyTorch's kaiming-uniform std 1/√(3 fan_in) and nn.Embedding's N(0, 1).
  These constants are not theory-derived. Theory-derived constants come only with the `UnitInit` (unit-scaling)
  gauge, which this comparison did not use, and was not meant to. So the gauge is the intended one, and the
  constants are a stated O(1) choice. The base std is read from a single sampled tensor (0.0720 vs nominal 0.0722,
  0.993 vs 1), an error of under 1% that does not matter here.

## Preregistration scored

| prediction | outcome |
|---|---|
| P1 ε null | **held**: identical to 1e-5 nats |
| P2 depth moves the proxy by 0.25–1.0 octave and the drift by ≤ 0.15 | **held**: −0.65; +0.09 / +0.01 |
| P3 init carries the drift difference toward μP's −0.40 | **failed**: init drift −0.20 / −0.25, the engine's own |
| P4 output init is the main drift contributor | **failed**: it is the smallest (−0.01 / −0.05). Input init is the largest (−0.24 at 256 only), and it does move the proxy most, as predicted |
| P5 no rule wrong; finite-width effect of O(1) constants | **held**, with a different mechanism: the shared offset is about −0.25, and the arm difference is grid rounding plus μP's flat proxy, not the constants' effect on drift |

## Verdict

**Finite-width effect plus grid rounding, not an engine bug.** Every configuration from the engine to μP has a one-off
64 → 128 drift of about −0.15 to −0.3 octave. A drift of that size is not a rule error: a wrong width exponent drifts
by about 1 octave per doubling, as SP does. The O(1) constants (the depth factor, the embedding std) shift where the
proxy optimum sits but barely change the drift. On dense the engine's extra regret is the +0.20 octave grid rounding
of its transferred lr. No minimal reproduction is needed, because there is no bug.

## Caveats

- Three seeds. The drift differences of 0.1–0.25 between variants are near the resolution (68% intervals ±0.02–0.10
  per optimum). Only the input-init swap at 256 (−0.24) and the all-swap (−0.15) are clearly non-zero, and the
  latter rests on μP's poorly conditioned proxy.
- Dense only. On the hybrids the engine's drift (−0.28 to −0.54) does exceed μP's (−0.37 to +0.30), and the
  architecture effect enters there: GDN 64's proxy optimum is poorly resolved, [−8.44, −7.51]. That gap is
  unexplained and open; it is a separate ablation on GDN and KDA at about 2× this cost.
- `init_depth` and `proxy_conditioning.py` are post hoc. The sweep-start dependence they expose also affects
  transfer_compare's μP proxy.

## Cost and files

339 ablation runs, 7.08 CPU-hours (4 single-thread workers). The endpoints reuse transfer_compare's logged runs.
- `variants.py`: the swaps.
- `check.py`: the bitwise endpoint check.
- `driver.py`: transfer_compare's adaptive protocol. Run as `python driver.py --variants eps,depth,…`.
- `offset_analysis.py`: writes `logs/analysis.md` and `logs/summary.json`.
- `proxy_conditioning.py`: the merged-grid bootstrap.

transfer_compare's `sweep.train` gained a `builder` argument.
