# CPU transfer on HDiT along four independent axes: pre-registration

Written and committed before any run of `experiments/hdit_transfer.py`. Changes before the first sweep run go in the
change log at the end, each with its reason; the criteria are never edited after a run. Results are reported as
measured. The method is task 35's (`experiments/hf_transfer_preregistration.md`), verbatim where it applies.

## Question

Through the public API only: with the base lr tuned on a small HDiT, does the engine's Adam lr optimum stay fixed when
`width_outer`, `width_mid`, `depth_outer` or `depth_mid` grows alone, and when two grow together, while SP's optimum
drifts along width? μP (TP5 Table 3) is the width baseline.

## Model, task, data

- `HDiT(width_outer=, width_mid=, depth_outer=, depth_mid=)` (`tensor_engine/model_zoo/hdit.py`): 32×32 images,
  patch 2, levels of 16×16 and 8×8 tokens, head dim 16 (heads grow with width), global cosine-similarity attention,
  mapping network at `width_outer`, HDiT's own zero inits.
- `experiments/hdit_diffusion.py`: CIFAR-10 ε-prediction, σ = exp(−1.2 + 1.2 z), noisy = (x0 + σ ε)/√(1+σ²),
  c_noise = log σ / 4, MSE on ε. Task 35's splits (the last 2500 of a fixed permutation of the training images are
  val, the other 47500 train; a fixed 2500 test images are test); pixels in [−1, 1]; no augmentation. Val and test
  images and their σ, ε are fixed. Val selects every constant; test is only reported.

## Engine version

The sweep runs on `cl-hdit` at the commit after task 48 item 1 (the merge / split derivation) lands, whatever it
changes. Each run records its commit, a dirty flag and the git tree hash of `tensor_engine/`; the analysis refuses runs
whose trees differ. No rule changes during the sweep.

## Arms

All arms: AdamW β (0.9, 0.95); 300 steps, batch 32, linear warmup over 2% of the steps, then cosine to 10% of peak;
fp32, CPU, one thread per run. **Matched policies from the start:** no arm clips; no arm decays a 1-D tensor; every
arm decays ≥2-D tensors (SP and μP at 0.1, the engine at its rule × 0.1). Task 35's first comparison was confounded by
exactly these two differences and its follow-up removed them; here the arms differ only in init, lr, ε and the ≥2-D
decay coefficient. (HDiT's 1-D tensors include the per-head attention temperature, init 10.)

| arm | init | optimizer groups |
|---|---|---|
| **SP** | the model's own: PyTorch default (uniform, variance 1/(3 fan_in)) and HDiT's zero inits | one lr; ε 1e-8 |
| **μP** | SP's, except nonzero output tensors: std × ñ^(−½) | as SP; hidden and output lr ÷ ñ |
| **Engine** | `trace_hdit` → `derive` → `parameterize(…, ADAM)` (default gauge); `scale` = the condition; `Traced.init_`, `Traced.apply_multipliers(…, factors=derivation.factors)` | `Traced.param_groups(…, base_eps=1e-8, base_weight_decay=0.1, base_betas=(0.9, 0.95))` into `torch.optim.AdamW`; 1-D groups' decay set to 0, nothing else changed |

- **Engine.** Traced with `check=False` (HDiT's sliced-feature reshape has no executable rule), width axes at
  (proxy, 2 × proxy) and depth axes at (1, 2): the frontend traces one block per stack, so depth bases must be 1,
  as the proxy's are. Rules are ratios to the trace base, so the base lr is the engine's lr at the proxy, where it
  differs from SP only in its init law (Gaussian at the base build's std). A run refuses to start on
  `derivation.issues`, on any `Undetermined` lr / ε / weight-decay / β rule it uses, or on a rule AdamW cannot
  execute (task 35). Stated assumptions, coupled rules and the rule table go in the results. At 5cce0bd (derived for
  this design, nothing trained): no issues, nothing undetermined, one coupled rule: the middle stack's zero-init
  output projections get lr = min(depth_mid⁻¹ width_mid⁻¹, depth_mid^(−½) width_mid⁻¹ width_outer^(−½)) (ratios);
  growing `width_outer` alone binds the second piece, `depth_mid` alone the first, and `wo_lm` grows along
  their crossing.
- **μP** (TP5 Table 3, base-width form, `docs/papers/tp5.md` §4). SP's init already has Table 3's hidden and input
  variance ∝ 1/fan_in (TP5's SP, TP5.tex:398-399), so only output tensors change: variance 1/fan_in² is
  1/(fan_in·ñ) in base-width form (`eqn:MUPMLP_basewidth`), so std × ñ^(−½). (Task 35's hidden × ñ^(−½), output
  × ñ^(−1) were relative to a constant-std SP.) Zero inits stay zero (TP5.tex:1108-1110). Adam lr ÷ ñ for hidden and
  output, ñ = the tensor's fan_in at the condition over its fan_in at the proxy (fan_in replaces n under varying width
  ratios, TP5.tex:2527-2534). SP's uniform law is kept, though Table 3 assumes Gaussian (TP5.tex:1361-1364).
- **μP roles** from shapes, never names (task 35, the `mup` package's method): build at the proxy widths and with the
  condition's grown width axes doubled, at the condition's depths; (fan_out, fan_in) ratios (2, 2) = hidden,
  (1, 2) = output, otherwise input; 1-D = vector. An ungrown dim is finite: a tensor with none grown is scalar-like
  and held at SP (TP5.tex:1091-1102), as Table 3's input column already is for Adam. For HDiT:

| tensor (fan_out × fan_in) | `wo` | `wm` | `w` |
|---|---|---|---|
| `patch_in` (wo × 12) | input | – | input |
| outer-level, mapping and outer AdaRMSNorm matrices | hidden | – | hidden |
| `merge` (wm × 4·wo) | **output** | input | hidden |
| middle AdaRMSNorm linears (wm × wo, zero init) | output | input | hidden |
| middle-level matrices | – | hidden | hidden |
| `split` (4·wo × wm) | input | **output** | hidden |
| `patch_out` (12 × wo, zero init) | output | – | output |
| 1-D (norm gains, attention temperatures, `split.fac`) | vector | vector | vector |

  "–": no grown dim (SP). Attention is unchanged: head dim is fixed and heads grow (TP5.tex:2521-2525), and HDiT
  normalises q and k. At the proxy every ñ is 1, so μP *is* SP there and uses SP's proxy runs and fit.
- μP is width-only: on depth sweeps it equals SP and is not run. Nor on the cross pairs: there it differs from SP
  along one width axis only, which that axis's own sweep measures, and the budget has no room.

## Conditions

Proxy: width_outer 32, width_mid 64 (HDiT's default 1:2; 2 and 4 heads), depth_outer 1, depth_mid 1. A condition's
coordinate x is the number of doublings of its grown axes from the proxy (equal for both axes of a pair).

| sweep | grows | conditions (proxy in bold) | arms | gate |
|---|---|---|---|---|
| `wo` | width_outer | 16, **32**, 64, 128 | SP, μP, Engine | W |
| `wm` | width_mid | 32, **64**, 128, 256 | SP, μP, Engine | W |
| `lo` | depth_outer | **1**, 2, 4 | SP, Engine | L |
| `lm` | depth_mid | **1**, 2, 4 | SP, Engine | L |
| `w` | width_outer, width_mid | (16, 32), **(32, 64)**, (64, 128), (128, 256) | SP, μP, Engine | W |
| `l` | depth_outer, depth_mid | **(1, 1)**, (2, 2), (4, 4) | SP, Engine | L |
| `wo_lm` | width_outer, depth_mid | **(32, 1)**, (64, 2), (128, 4) | SP, Engine | L |
| `wm_lo` | width_mid, depth_outer | **(64, 1)**, (128, 2), (256, 4) | SP, Engine | L |

- The proxy is shared by every sweep; a sweep's **target** is its farthest condition. Width sweeps span 3 doublings
  (gate 2.1); depth cannot go below 1, so sweeps with a depth axis span 2.
- **Pairs.** `w` and `l` are ordinary width and depth. The cross-level pairs grow one level's width with the other
  level's depth: `wo_lm` the outer level's readouts (merge, the conditioning) into a deeper middle stack, plus the
  coupled rule; `wm_lo` the middle level's readout (split) into deeper outer stacks. The same-level pairs
  (`wo`+`lo`, `wm`+`lm`) are not run: they are the ordinary joint width-depth question inside one level, with no
  merge / split path between the grown axes, and `wo`+`lo`'s target is the costliest condition of the six pairs.

## Grids and seeds (task 35, verbatim)

- lr grids are half-octave (×√2) in log₂ lr. The proxy's grid for every arm is the 7 points centred on log₂ lr = −9
  (the 2026-09-30 HDiT sweeps found optima near 2^−9; a centre only). Every other condition's grid is the 7 points
  centred on its arm's seed-1 optimum (the parabola vertex over seed 1's best point ± 1, else seed 1's best point) at
  the nearest already-run condition of the same sweep, rounded to the grid; conditions run outward from the proxy.
- A grid whose seed-1 minimum is at an edge is extended by 2 points on that side, at most 4 times; a curve still
  without an interior minimum has an undetermined optimum.
- Seed 1 runs the grid. Seeds 2 and 3 run seed 1's best point and its two neighbours. If the seed-averaged minimum of
  those three is at an end, seeds 2 and 3 run the next point outward (and seed 1 too if missing), at most twice.
- A seed controls the init (including HDiT's random Fourier-feature buffer), the training images and their noise,
  and nothing else. Every arm runs seeds 1–3 (but see the budget rule). A diverged run (non-finite training or val
  loss) has loss = ∞.

## Analysis (task 35, verbatim, with x for log₂ width)

- **Optimum** per (arm, condition): the vertex of the parabola in log₂ lr through the seed-averaged val losses at the
  seed-averaged best point and its two neighbours; undetermined if the best is at an end of the 3-seed points, any of
  the three is ∞, or the parabola is not convex.
- **Drift slope** per (arm, sweep): least-squares slope of the optimum vs x, octaves per doubling (needs 3 determined
  optima). **Range:** max − min of the optima.
- **Seed ranges:** per seed, the vertex through that seed's losses at the final three points if convex with an
  interior minimum, else its best of the three; per-seed slopes and ranges, min and max reported. A verdict whose
  aggregate and per-seed slopes or ranges straddle its threshold is "pass/fail (noise-limited)".
- **Transfer at the target** (test loss): Engine at the proxy's optimum base lr (the grid point nearest the proxy's
  fitted optimum), 3 seeds, vs tuned SP (its seed-averaged best grid point), 3 seeds. "Engine matches tuned SP" iff
  the gap between the 3-seed means is within the larger 3-seed range; otherwise the gap's sign and size are reported.
  Where μP runs: Engine-transfer vs μP-transfer and tuned Engine vs tuned μP by the same rule. SP-transfer is
  reported beside them, with per-seed paired differences and per-seed optimum shifts (target − proxy). Transfer
  points not run in the sweep are run with 3 seeds after it and feed no optimum.

## Gates (one verdict per sweep)

- **W** (`wo`, `wm`, `w`; gate 2.1's thresholds): Engine's optimum determined at every condition, range ≤ 0.75
  octaves, |slope| ≤ 0.25 octaves per doubling; **and** SP's slope < 0 (TP5 Table 3: SP Adam needs hidden lr ∝
  1/fan_in). If Engine fails and μP has range > 0.75 or |slope| > 0.25, the failure is read as finite-size first; if
  μP passes and Engine fails, it is an engine finding. μP is reported, not gated.
- **L** (`lo`, `lm`, `l`, `wo_lm`, `wm_lo`): Engine's optimum determined at every condition, range ≤ 0.75 octaves,
  |slope| ≤ 0.25 octaves per doubling (of both axes for a pair). No SP criterion, no μP reading.
- "Transfers along every axis and pair" iff all eight pass; otherwise each sweep's verdict and checks are reported.

**A failure** is an engine finding to diagnose, never a reason to re-tune: the coordinate check along the failing
sweep's axes (`experiments/coord_check_axes.py`) and `validate.module_conformance` at the failing condition, recorded
in `docs/findings_log.md`. A rule changes only after a derivation, and is then validated by a new pre-registered sweep.

## Budget

Timing script (idle box, one thread, batch 32, random tensors, forward + backward + AdamW; no lr grid, no losses
compared, nothing selected): seconds per step, and per 250 eval images, at (wo, wm, lo, lm):

- proxy 0.150, 0.42 (0.145–0.18 s/step over four repeats; two concurrent runs were 0–15% slower each);
- `wo`: 16 → 0.064, 0.24; 64 → 0.293, 0.96; 128 → 0.680, 2.75. `wm`: 32 → 0.121, 0.41; 128 → 0.153, 0.46;
  256 → 0.283, 0.87;
- `lo`: 2 → 0.253, 0.60; 4 → 0.491, 1.15. `lm`: 2 → 0.160, 0.42; 4 → 0.239, 0.53;
- `w`: (16, 32) → 0.079, 0.20; (64, 128) → 0.302, 1.15; (128, 256) → 0.795, 4.34. `l`: (2, 2) → 0.263, 0.85;
  (4, 4) → 0.564, 1.40;
- `wo_lm`: (64, 2) → 0.328, 1.00; (128, 4) → 0.721, 3.00. `wm_lo`: (128, 2) → 0.269, 0.70; (256, 4) → 0.595, 1.34.

A run (300 steps + 5000 eval images) takes 53 s at the proxy and 325 s at the `w` target. With 8 seed-1 runs per arm
and condition (7 + extensions), 6 for seeds 2–3 and 2 transfer runs per arm at each target, the plan is 25.7
core-hours idle: 6.4 h wall at 4 runs; 7.7 h if the box's load makes runs 1.2× slower (load factor f).

- **Budget rule (time only, fixed now):** after the proxy's seed-1 grids, f = median seconds of their non-diverged
  runs / 53 is written to the results once. If f > 1.24 (25.7 f / 4 > 8 h), `wm_lo` is dropped (23.2 core-hours); if
  also f > 1.38, μP runs seed 1 only (21.4 core-hours), task 35's budget drop. No non-proxy run exists at that point.
  Nothing else is ever dropped; the plan then runs to completion.
- 300 steps, not task 35's 400: at 400 the plan is 32.7 core-hours (9.8 h at f = 1.2), and still 8.1 h without
  `wm_lo` and with μP at one seed. All four pairs and three seeds per arm were judged worth more than a third more
  steps at an already early stage.

## Known limits, stated now

- Below TP5's minimum scale for transfer (width 256, depth 4, batch 32, sequence 128, 5000 steps; TP5.tex:626):
  300 steps (a fifth of an epoch), width_outer from 16 (one head), depths 1–4. Optima reflect early training.
- Few sizes: with 4 conditions the slope's standard error is about 0.45× one optimum's, with 3 about 0.7×. The proxy
  is at the bottom of every depth axis; depth 1 is a one-block stack.
- Warmup is 6 steps, shorter than β₂ = 0.95's ~20-step memory (the protocol fixes 2%).
- `check=False`: the frontend's graph-equals-model check does not run on HDiT (todo P0.10.1).
- Global attention, not the reference HDiT's neighbourhood attention at high resolution.
- SP may not drift along `wm` (the middle level is a small part of the network); the gate reports each check, so
  that failure reads as a sweep without power, not an engine failure.
- Init laws differ: SP and μP uniform, the engine Gaussian at the same base std.

## Implementation (`experiments/hdit_transfer.py`, written against this document)

- CLI: `run --data <cifar folder> --out results/hdit_transfer [--sweeps wo,wm,...] [--workers 4]`, `analyze --out`,
  `plot --out`. One scheduler over the requested sweeps on a spawn pool of single-threaded workers. Resumable: one
  JSON per run (`runs/o{wo}_m{wm}_do{lo}_dm{lm}_{arm}_k{k}_s{seed}.json`: condition, arm, log₂ lr, seed, steps,
  val, test, diverged, seconds, commit, dirty flag, `tensor_engine/` tree hash); the schedule is a pure function of
  the run files; `protocol.json` written once and refused if it differs.
- Import from `experiments/hf_transfer.py`, never copy: `LOG2_STEP`, `grid_index`, `vertex`, `seed_optimum`, `mean`,
  `seed1_grid`, `seed1_optimum`, `plan`, `Fit`, `fit_condition`, `ls_slope`, `arm_stats`, `gate` (kind "W" / "L"),
  `transfer_claim`, `paired_differences`, `seed_shifts`, `lr_factor`, `code_version`, `_write_atomic`, `_json_safe`;
  generalise its `_drive` to take the execute function (updating its callers). The `Protocol` here carries the
  fields those read (`radius`, `extend_by`, `max_extensions`, `max_shifts`). From `experiments/hdit_diffusion.py`:
  the data and `trace_hdit`.
- New: `Protocol`, the sweeps table, conditions (wo, wm, lo, lm) ordered outward by |x|, centring / points / fits /
  transfer points per sweep (the proxy shared; μP's proxy = SP's runs), μP roles and groups, the three arms, the
  training loop and eval, the budget rule (`budget.json`), `engine.txt` (stated assumptions, coupled rules, rule
  table; written once, refused if a later process derives another), `summary.json` and a printed report (per sweep:
  optimum table, gate checks, transfer table, claims, paired differences, seed shifts; overall verdict), plots (val
  loss vs log₂ lr per condition; optimum vs x per sweep).
- `tests/test_hdit_transfer.py` (fast tier): conditions and coordinates; the schedule on a synthetic landscape with
  the shared proxy and μP's aliasing; the role table above, tensor by tensor; μP init and lr equal to Table 3's at a
  non-proxy condition and to SP's at the proxy; matched policies in every arm; the engine's refusals; the budget
  thresholds; refusal of mixed engine trees; a toy run / resume / analyze / plot on synthetic data.

## Change log

(none)
