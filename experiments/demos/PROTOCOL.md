# Cross-architecture transfer demos: base constants tuned once on dense Llama, zero-shot to 3:1 delta-rule hybrids

Pre-registered: written before any GPU run. The "Predictions" block and `predictions.json` are generated from the
engine's derivations (`python -m experiments.demos.predictions --write`) and committed before the first run; the
registered commit is the one the runs record. Every GPU launch's rank 0 refuses to start any training unless
`predictions.json` is committed unmodified and equals a regeneration from the committed code at the training sequence
(`predictions.registered`), and logs its SHA-256 (`vast.run`, ROOT/launches.jsonl). Changes after a phase starts go to
the change log with their reason; a phase's verdicts are never edited after it ran. Single source of the plan's numbers:
`experiments/demos/plan.py`.

## Questions

Three architectures on one Llama skeleton: **dense** (every layer attention), the **GDN hybrid** and the **KDA hybrid**
(in each group of 4 layers, 3 delta-rule mixers then 1 attention layer).

1. **Cross-architecture transfer (the headline).** The base lr is tuned once, on dense at the proxy width. Used zero-shot
   on each hybrid, with the hybrid's own engine-derived rules, at every width: is it as good as SP and μP tuned on that
   hybrid at that width?
2. **Width transfer, per architecture.** Does the Engine's base-lr optimum stay fixed as width grows 256 → 2048, and does
   each baseline's drift where its exponents differ from the engine's (gate 2.1)?

## Model

`experiments/models/llama.py`, one skeleton: pre-RMSNorm, untied embeddings, no biases, head dim 64, depth 4, vocabulary
50304, sequence 1024, the SwiGLU FFN (hidden 11d/4), bf16 autocast with fp32 master weights and optimizer states. The
blocks' token mixers follow the architecture's layer pattern (`plan.VARIANTS`, `llama.layer_mixers`): dense
`attention`; the hybrids `gdn, gdn, gdn, attention` and `kda, kda, kda, attention` (at depth 4: one group). Depth is
fixed and not traced: the engine scales along width only, and depth's constants are absorbed by the tuned base lr,
which every width and architecture receives at the same depth.

- **Attention**: GQA (kv heads = heads / 4), RoPE, QK-norm a parameter-free per-head RMSNorm, on in every attention
  layer of every architecture (the release Llama's).
- **Delta mixers** (`DeltaMixer`, GDN and KDA identical but for the decay): q / k / v projections, short causal
  convolutions (4 taps) + SiLU, L2-normalised q / k, a sigmoid write strength per head, the bounded decay
  exp(−5 sigmoid(logit + b)) (Kimi K3 Eq. 5, `docs/papers/kimi_k3.md` §2), the gated delta rule, a head-wise RMSNorm
  (eps a fixed 1e-6, `llama.OUTPUT_NORM_EPS`) and a full-rank sigmoid output gate. GDN: logit from a width → heads
  projection (`a_proj`), one decay per head. KDA: logit from width → 64 → heads × 64 (`f_down`, `f_up`), one decay per
  key channel. The bias b is a constant −4 (retention ≈ 0.91 per position at init) in every arm. Deviations from the
  published layers: the same bounded decay map for both, and no per-head e^A temperature.
- **Executors.** The engine traces the reference scan (`torch_ops.delta_rule`); training runs `fast=True`,
  `chunked_delta_rule` (16-position tiles, float32 outside autocast). Before step 0 every run checks that each fast
  module's output and parameter gradients equal the reference path's in float64 within 1e-10 of their largest entry
  (`arms.assert_fast_matches_reference`), and refuses to start otherwise.

## What transfers from dense to a hybrid

The engine derives every architecture with `unresolved == []` at the demos' trace (width traced, depth fixed;
"Predictions"). Its rules are monomials in width relative to the proxy (MultiplierFree gauge), so at the proxy every
group's lr, init and ε are the protocol's base values and above it each group carries its own width exponents. The
O(1) base constants are what the engine leaves open.

- **Transferred:** one number, the Engine's base lr (log₂), seed 1's best on dense at the proxy (`plan.proxy_optimum`
  of `plan.SOURCE`). Everything else (β, ε, weight decay, warmup, schedule, batch, tokens, init constants) is a fixed
  protocol constant, the same in every architecture and arm.
- **Groups dense also has** (embedding, the MLPs and every norm, the head, the hybrid's attention layer): the dense base
  lr times the hybrid's own engine coefficient. Every parameter name the two share has dense's rule exactly
  ("Predictions": 0 of 27 differ; the delta mixers' q / k / v / o, same names as dense's attention projections,
  are other modules and listed with their own rules).
- **Delta-rule-only groups** (GDN `a_proj`; KDA `f_down`, `f_up`; every delta mixer's q / k / v / β / gate projections,
  convolutions and decay bias): the same, the engine's rule with the dense global base lr.
  The engine gives each a rule relative to the shared base (`f_up` and the convolutions an input-like width exponent 0,
  `f_down` an output-like one, the decay bias a vector-like one, the rest hidden-like), so none needs a constant of its own. Stated: the O(1) per-group
  constants are equal, the convention the dense tuning itself rests on (one global base lr, no per-group tuning).
- **Not transferred:** no per-group constant. The role match of `cross_arch.architecture_part` (arm (d)'s export,
  generated below) matches the embedding, the MLPs and their norms, the final norm and the head at their exact keys;
  the hybrid's attention block and its norm are ambiguous among dense's four, the delta mixers and their norms have no
  candidate. κ is undetermined at **every** hybrid group: the first-step constants refuse the delta mixers' L2 norm of
  q / k, and that refuses the whole first-step pass, matched groups included. No κ-conversion fires.
- **Tuned on the hybrid itself** (reported as such, never the headline's Engine): the Engine's own proxy optimum on each
  hybrid (phase P), for the cost of transferring dense's base lr instead of tuning it ("Statistics").

## Data

The release corpus and pipeline (`experiments/release/PROTOCOL.md`, "Data"): FineWeb-Edu `sample-100BT`, GPT-2 BPE,
crc32 split, seeded windows. Every run trains 2²⁷ tokens at batch 256 × 1024 (512 steps), at every width. The loss
every verdict reads (`plan.LOSS`) is the final **EMA weights'** loss on the fixed validation windows (the first
`final_eval_tokens` = 10·2²⁰ tokens of the val split, the same windows for every run): an EMA of the parameters with a
half-life of `plan.EMA_HALFLIFE` = 32 steps (1/16 of a run), kept in fp32 and checkpointed (`RunConfig.ema_halflife`,
`train.py`). The raw final weights' loss is recorded beside it, not read.

- **Why.** Averaging the last iterates removes most of the last-step fluctuation of the final weights, the per-run
  noise σ that sets the seeds (r = σ/(κh²), "Seeds"); the group-sequential looks turn any reduction into fewer seeds.
- **The engine's prediction is unchanged** (stated, not derived): the EMA's weights are fixed functions of the step
  index, the step count is 512 at every width, arm and architecture, so the evaluated parameters are one fixed
  step-indexed average of the iterates everywhere; a rule that keeps each iterate's width limit keeps the average's.
  The base lr is tuned on the same EMA loss, so an optimum the EMA shifts is shifted alike at every width.

## Arms

The release protocol's three arms (`experiments/release/PROTOCOL.md`, "Arms"; `experiments/release/arms.py`): SP
(N(0, 0.02), clip 1.0), μP (TP5 Table 3, width only, base width 256 = the proxy, clip 1.0) and Engine (`derive_for`
under Adam, MultiplierFree gauge; ratios along width, batch and tokens; no clipping). AdamW β (0.9, 0.95), ε 1e-8, wd
0.1, 2% warmup then cosine to 10%. Only the base lr is tuned. The headline's Engine lr is tuned on dense's proxy only (each hybrid's own proxy optimum centres its width grids and prices the transfer, "Statistics"); SP's and μP's
are tuned per condition (architecture and width). An engine run refuses to start on any unresolved issue or undetermined
rule.

## Phases

All grids are half-octave. Identity of a run: (architecture, arm, width, lr, seed); a run another phase already ran is
not repeated; μP at its base width (the proxy) is SP, run for run (`plan.run_arm`). An architecture the registered
predictions mark refused has no runs (`plan.cells`). `python -m experiments.demos.plan jobs PHASE` lists a phase's runs
from the finished ones.

| phase | runs |
|---|---|
| smoke | each architecture's Engine arm at d2048, 40 steps: measured MFU and peak memory |
| P | proxy d256, every architecture and arm: 9 points around the arm's release centre (Engine 2⁻⁸, SP / μP 2⁻¹⁰), seeds 1–3 (seed 1's best is the proxy optimum; seeds 2–3 are W2's, run early) |
| Px | seed 1's two points beyond the edge of its curve where its best is that edge, repeated until bracketed, at most `plan.EXTENSION_ROUNDS` = 3 times (then the optimum is beyond the grid, `plan.BeyondGrid`) |
| W1 | d512, d1024, d2048: 7 points centred on the cell's proxy optimum, seed 1 |
| Wx | as Px at d512–d2048 |
| W2 | every width whose optimum is bracketed: the cell's compared seeds (`plan.compared`) on seed 1's finite block (`sweep.finite_block`), look by look until the cell stops ("Seeds"); the Engine also at its own proxy optimum at every width |
| X | each hybrid's Engine at dense's Engine proxy optimum (the cross-architecture zero-shot), every width, the first look's 8 compared seeds (`plan.fixed_seeds`; mostly already on its grid) |
| D | arm (d) ("Arm (d)"), only for pairs its frozen export lets fire (none today) |

## Seeds

Gate 2.1 and τ are unchanged; how many compared seeds it runs is not. At the registered calibration laws' own noise the
fixed design needed 35–47 compared seeds for 0.95 power (the counts at f = 1 below), from synthetic laws with an
assumed noise-to-curvature ratio r = σ/(κh²) (≈ 0.33 on the cubic family). `python -m experiments.demos.seed_design`
evaluates the options at the demos' design (`power.DESIGNS["width"]`: plan's grids, centres and extensions and the
shipped gate), each law's noise sd and tilt scaled by f (f = 1: the registered laws), seed 7. Columns of the sequential
table: power at drift 0 / mean compared seeds spent there / the pass rate at drift ±τ (the larger) / mean seeds there.
That pass rate is unconditional: on the double well some draws' estimand on the blocks the runs choose lies inside
±τ (the fixed gate at 40 seeds passes 0.09–0.10 of the quartic's ±τ draws, 0.00 of those whose estimand is in the null,
`coupled_optimum.gate_rates`).

<!-- seed designs: written from `python -m experiments.demos.seed_design table --designs per-seed joint pocock obf --reps 100 --noise 0.5 1.0` and `... table --designs ssr` (200 draws); do not edit -->

100 draws, seed 7.

Estimators at the registered laws (f = 1): seeds for 0.95 power (> 64: none found), and the size, the largest pass rate at drift ±τ over (8, 16, 40) compared seeds.

| estimator | cubic | edge | quartic | mnar | diverge | size |
|---|---|---|---|---|---|---|
| per-seed | 17 | 15 | 31 | 17 | 21 | 0.740 |
| joint | > 64 | 3 | 2 | > 64 | > 64 | 1.000 |

Sequential designs, per law and noise f: power at drift 0 / mean compared seeds there / the size (the larger pass rate at drift ±τ) / mean seeds at ±τ.

| design | f | cubic | edge | quartic | mnar | diverge |
|---|---|---|---|---|---|---|
| pocock | 0.5 | 1.00 / 15.5 / 0.000 / 40.0 | 1.00 / 15.2 / 0.000 / 40.0 | 1.00 / 17.1 / 0.010 / 39.8 | 1.00 / 20.5 / 0.000 / 40.0 | 0.91 / 28.7 / 0.000 / 40.0 |
| pocock | 1.0 | 0.87 / 36.9 / 0.000 / 40.0 | 0.91 / 35.2 / 0.000 / 40.0 | 0.63 / 39.2 / 0.090 / 40.0 | 0.87 / 37.4 / 0.000 / 40.0 | 0.76 / 37.9 / 0.000 / 40.0 |
| obf | 0.5 | 1.00 / 16.2 / 0.000 / 40.0 | 1.00 / 16.2 / 0.000 / 40.0 | 1.00 / 17.8 / 0.010 / 39.8 | 1.00 / 21.0 / 0.000 / 40.0 | 0.90 / 29.4 / 0.000 / 40.0 |
| obf | 1.0 | 0.94 / 36.5 / 0.000 / 40.0 | 0.96 / 34.3 / 0.000 / 40.0 | 0.78 / 39.2 / 0.090 / 39.9 | 0.94 / 36.8 / 0.000 / 40.0 | 0.83 / 37.9 / 0.000 / 40.0 |

200 draws, seed 7.

Sequential designs, per law and noise f: power at drift 0 / mean compared seeds there / the size (the larger pass rate at drift ±τ) / mean seeds at ±τ.

| design | f | cubic | edge | quartic | mnar | diverge |
|---|---|---|---|---|---|---|
| ssr | 0.5 | 0.95 / 14.9 / 0.000 / 16.2 | 0.96 / 15.2 / 0.000 / 15.2 | 0.08 / 8.0 / 0.000 / 8.0 | 0.65 / 18.2 / 0.000 / 19.3 | 0.55 / 26.0 / 0.005 / 26.9 |
| ssr | 0.7 | 0.93 / 24.7 / 0.005 / 26.1 | 0.94 / 23.9 / 0.000 / 24.4 | 0.01 / 8.0 / 0.000 / 8.0 | 0.89 / 26.6 / 0.005 / 27.9 | 0.73 / 31.2 / 0.005 / 32.0 |
| ssr | 1.0 | 0.88 / 36.0 / 0.000 / 35.2 | 0.91 / 35.9 / 0.005 / 35.8 | 0.00 / 8.0 / 0.000 / 8.0 | 0.88 / 36.3 / 0.000 / 35.5 | 0.82 / 38.1 / 0.000 / 37.5 |

<!-- /seed designs -->

<!-- seed counts: generated by `python -m experiments.demos.seed_design counts`; do not edit -->

Blinded re-estimation's count table (evaluated, not registered; `seed_counts.json`, 200 draws, seed 7): per law, r (the pilot's reading, `law_ratio`) → compared seeds for 0.95 power at drift 0 (— : more than 64).

| law | f = 0.35 | f = 0.5 | f = 0.6 | f = 0.7 | f = 0.85 | f = 1.0 | f = 1.2 |
|---|---|---|---|---|---|---|---|
| cubic | 0.115 → 8 | 0.165 → 13 | 0.198 → 16 | 0.231 → 22 | 0.280 → 29 | 0.330 → 38 | 0.396 → 58 |
| edge | 0.115 → 8 | 0.165 → 11 | 0.198 → 15 | 0.231 → 20 | 0.280 → 26 | 0.330 → 35 | 0.396 → 49 |
| quartic | 0.015 → 10 | 0.021 → 15 | 0.025 → 19 | 0.029 → 25 | 0.036 → 34 | 0.042 → 45 | 0.050 → 64 |
| mnar | 0.115 → 22 | 0.165 → 22 | 0.198 → 22 | 0.231 → 25 | 0.280 → 29 | 0.330 → 38 | 0.396 → 58 |
| diverge | 0.115 → 42 | 0.165 → 42 | 0.198 → 42 | 0.231 → 42 | 0.280 → 42 | 0.330 → 47 | 0.396 → 58 |

<!-- /seed counts -->

| option | seeds for 0.95 power | size | robust | verdict |
|---|---|---|---|---|
| fixed 40 (the old design) | 35–47 at f = 1 | ≤ 0.005 in the null; 0.10 unconditional on the double well | yes | worst case of every option |
| (a) per-seed optima | 15–31 at f = 1 | 0.74 (double well) | no | rejected: a per-seed argmin's mean is not the estimand (findings 2026-11-07) |
| (a) joint parabola, slope TOST | > 64 or 2–3 | 1.00 (double well) | no | rejected: the parabola's vertex is biased by the cubic asymmetry |
| (b) blinded re-estimation | E 15 / 36 at f = 0.5 / 1 | ≤ 0.005 | level yes (proof: compared seeds disjoint from the pilot), power no | rejected: power 0.55–0.65 on the divergence laws and 0.08 on the double well at f = 0.5 (a 3-seed pilot cannot see what drives their count) |
| (c) group-sequential, O'Brien–Fleming | E 16 / 36.5 at f = 0.5 / 1 | ≤ 0.05 by proof; 0.09 unconditional on the double well, ≤ 0.01 elsewhere | yes | **registered** |
| (c) group-sequential, Pocock | E 15.5 / 37 | as obf | yes | rejected: power 0.87 at f = 1 |

**Registered (2026-11-13, before any run): (c) O'Brien–Fleming-like looks, with (d) the EMA loss.**

- **Rule** (`plan.look`, `analyze.stops`). A gated cell (Engine, SP) runs its compared seeds 2..n + 1 in looks n ∈
  `plan.LOOKS` = 8, 16, 24, 40. At each look the gate runs at its share of the level, `plan.SPENDING` = 1, 3, 6, 10
  twentieths (every share of `verdicts.DRIFT_LEVELS` scaled); the cell stops at the first look whose gate passes, or
  whose verdict comes without the test (beyond grid, diverged, no test). W2 is relisted look by look
  (`plan.EXTENDING`). μP keeps 3 seeds (descriptive). No futility stop.
- **Level kept (proof).** Each look's gate has level ≤ its share × 0.05 (the gate's level is the sum of its tests' levels
  at any n, `claims.DRIFT_LEVEL`), so P(some look passes under the null) ≤ (1 + 3 + 6 + 10)/20 × 0.05 = 0.05 by the union
  bound, however the looks correlate.
- **Seeds.** Expected at drift 0: 16 / 36.5 seeds (cubic) at f = 0.5 / 1, against 40 fixed; under the null (drift ±τ)
  the cell runs to 40. SP, predicted to fall by up to an octave per doubling, stops at the first look wherever its drift
  is large. Power at f = 1: 0.94–0.96 on the single-well laws, 0.83 on the divergence law, 0.78 on the double well
  (100 draws, se ≈ 0.02; the fixed design reaches 0.95 at the counts' f = 1 column, 35–47 seeds). At look 8 a
  per-width sign test runs at 0.005/20/4, below the least one-sided p of 8 seeds (2⁻⁸): a width whose block holds a
  diverged compared run cannot pass before look 16.
- **(d)** The EMA's lower noise turns into seeds through the early looks: the lower σ, the earlier a cell stops. It
  cannot be quantified without GPU runs.

## Statistics

- **Width drift** (per architecture and arm): gate 2.1's test, `verdicts.optimum_drift`, unchanged: the OLS slope over
  log₂ width of the argmins of the local interpolants through each width's expected losses, with the compared seeds
  on seed 1's finite block, a diverged run a missing value (`analyze.curve`). τ = h/(2D) with D = log₂(2048/256)
  = 3 doublings: τ = 1/12 octave per doubling. A prediction "fixed" (the Engine's, and a baseline's "none") passes
  when the slope is shown within ±τ (TOST); "falls" when its upper bound is below 0; "rises" when its lower bound is
  above 0 (the same test on the negated lr axis); "mixed" is reported without a test. Each test is one-sided, at the
  cell's stopping look's share of 0.05 (`analyze.look_levels`; "Seeds").
  Gated on the Engine and SP arms; μP's 3 seeds make its slope and bounds descriptive. A width whose optimum lies
  beyond its extended grid decides without the test: "beyond grid, consistent" where the prediction drifts that way
  (falls: below; rises: above), else FAIL.
- **Cross-architecture headline** (`analyze.headline`; per architecture, baseline and width; dense above the proxy,
  each hybrid at every width): the Engine zero-shot from dense (the architecture's engine rules at dense's Engine proxy
  optimum) minus the baseline tuned on that architecture at that width (the best seed-mean point of its compared block),
  paired over the first look's 8 compared seeds (μP's 3; `plan.fixed_seeds`: fixed before any data, so no gate's stopping
  decision selects them; `verdicts.paired`). The baseline's best is chosen on the same seeds, which
  favours it. Verdict, each one-sided at 0.05 (`verdicts.non_inferior`, the release's divergence rules): "superior"
  where the difference is shown below 0, else "non-inferior" where it is shown below Δ, else "not shown". **Δ** =
  κ_lcb h²/8 (`analyze.margin`, the release's rule: the half-octave grid's own resolution), κ_lcb the one-sided 0.95
  lower bound on the curvature from the architecture's own Engine run on those 8 seeds at the proxy, at seed 1's best ± 1
  (`verdicts.curvature_bound`, one look); no positive bound, no Δ (undetermined). Δ's bound holds at 0.05 too, so a
  verdict's unconditional level is ≤ 0.10, as the release's. SP is gated; μP (3 seeds) descriptive.
- **Cross-architecture cost** (`analyze.cross_costs`; per hybrid and width): the hybrid's Engine at dense's proxy optimum
  minus at its own, paired over the same 8 seeds (`verdicts.interval`), with its diverged count, and the octaves from
  dense's optimum to the hybrid's own. Reported, not a gate: the price of transferring instead of tuning on the hybrid.
- A cell whose seed-1 grid diverged everywhere, or whose proxy optimum lies beyond its extended grid, is undetermined
  (`plan.Diverged`, `plan.BeyondGrid`): no later phase runs it.
- **Prediction rule** (the stated reading that turns exponents into drift directions; not a theorem): for an SP / μP
  arm, δ_p is its update entry exponent minus the engine's along width, per trained parameter
  (`predictions.drift`). If the engine's coefficients keep the optimum fixed, a global base lr can follow only a
  compromise of the mismatched groups: its slope is read within [−max δ_p, −min δ_p]; "falls" if every nonzero δ_p is
  positive, "rises" if every one is negative, "mixed" otherwise, "none" if all vanish. Init mismatches and the
  engine's derived multipliers (`Derivation.factors`, which the baselines lack) are listed, not read.
- `python -m experiments.demos.analyze --root ROOT` computes every verdict.

## Arm (d): theory-converted constants across a pair (d-init)

The release's arm (d) (`experiments/release/PROTOCOL.md`; `docs/research/cross_arch_conversion.md` §6, Theorem S's
second form) on each `plan.PAIRS` pair, A → B, Engine arm, at the proxy, with κ at init from the engine (d-init) in
place of a measured κ. Registered, not run: a pair runs only once its preconditions hold (below, generated).

**Why per-group optima.** The rule S = D rests on a and on A's constants being per-group optima. With the demo's one
global base lr on both sides, additive (Q) gives D − S = Σ_h [q_h(c*_A κ_g/κ_h) − q_h(c_a)] over the matched non-gated h
(q_h: h's risk term, c_a: B's global optimum). That is not 0 unless every κ_g/κ_h is equal, so a conversion that beats a
would read "fail". The arm therefore tunes each group on both variants first, as the release does per role.

- **Per-group optima** (`plan.arm_d_scan`). On A and on B, from the variant's Engine proxy optimum c*
  (`plan.proxy_optimum`): one coordinate pass over the stepped engine groups in graph order (with depth untraced, each
  block's groups are their own), each group's lr times 2^m (`RunConfig.group_lr`), m ∈ `plan.ARM_D_SCAN` (−2…2), seed
  1, the groups already scanned held at their fits; where the best is an edge, two points beyond it (1 and 2 octaves),
  at most `plan.EXTENSION_ROUNDS` times (then undetermined). A fit is the parabola's vertex over the best point ± 1,
  unrounded (`arm_d.vertex`; the best point itself where a neighbour diverged). This gives c*_A,g and c*_B,h.
- **W_q / W_k.** The attention logits read q·k, so the loss is nearly flat along log c_q − log c_k (a ridge in
  log c_q + log c_k). One coordinate pass lands somewhere on the ridge: each fitted c*_q, c*_k is not identified on
  its own, only their sum. This costs a and D little (flat direction), but the per-group signature below is read for
  the pair's sum only. The pass is not run jointly.
- **Inputs** (frozen, `arm_d_inputs.json` and the block below, `python -m experiments.demos.architecture_part --write`;
  `--check` and `test_arm_d_inputs_are_current` find it stale): per pair the match, κ_g and κ_h (6 significant
  digits), e_h/e_g at the proxy, shares, gates, each variant's stepped groups and engine-arm refusal
  (`cross_arch.architecture_part` on both variants' engine-arm traces at the proxy config, first step at B's batch,
  betas and the trace's sequence `predictions.TRACE_SEQ`). The analysis and the plan read only
  this export. Nothing measured.
- **α̂.** The demo trains one horizon, so it has none. α̂ enters only through (e_h/e_g)^(1/(α̂+1)) where a matched
  group's ratio ≠ 1; the conversion refuses such a group without α̂ (`arm_d.conversion`). A pair with a ratio ≠ 1 needs
  A's per-group optima at a second horizon (c*_T ∝ T^(−α/(α+1))), which the plan does not run.
- **Conversion** (`arm_d.conversion`). A matched group h of B gets c_B,h = s_h Σ_g c*_A,g (κ_g/κ_h)(e_h/e_g)^(1/(α̂+1))
  over its matches g (s_h = 1/m for one of m factors of a composed map, `FACTORISED_RATE_SPLIT`; else 1).
- **U** (`arm_d.unconverted`), each stepped B group once: the unmatched, the gated (non-empty gates), and the matched
  ones with κ_g or κ_h undetermined. No taring.
- **Runs on B** (phase D, `plan.arm_d_plan`; seeds `plan.ARM_D_SEEDS` = 2–4): a = B at c*_B,h; b = B zero-shot at A's
  proxy optimum, a matched group at c*_A,g of its one match (several matches: refused), an unmatched one at c*_A;
  d0 = the conversion, U at its b value; d1 = d0 times one global scalar re-tuned on B (a `plan.ARM_D_GRID`-point
  half-octave grid around 1 at seed 1, then the seeds at its best); per stepped group h, a replacement run (a but h at
  its b value), reg_h(b) = R − a. R = proxy val loss. A run is named by a digest of its base lr and group multipliers,
  so a point several steps ask for runs once. `python -m experiments.demos.plan jobs D` lists the next step's runs from
  the finished ones (each scan step waits for the one before); rerun it until it lists none.
- **Rules** (`arm_d.verdict`). The release's: per seed I_b = (b − a) − Σ_h reg_h(b), S = Σ_{h∈U} reg_h(b), D = d0 − a;
  void if |I_b| > 2 SE(I_b), else pass if |D − S| ≤ 2 SE(D − S), else fail. Secondary, H = ½(b − a): substantial,
  inconclusive or insufficient as D − H is below −2 SE, within ±2 SE, or above 2 SE. Each SE is the per-seed values'
  sd over √3 (2 df); a diverged run makes the verdict undetermined. Reported: D1 = d1 − a, and per converted group
  log₂(c_B,h / c*_B,h) (the release's spectral-shape signature). Prediction: pass, under the additive premise and the
  premise that κ at init stands for Theorem S's κ (`KAPPA_AT_INIT`).
- **Deviations from the release arm.** Groups, not roles; per-group scans on both sides, not role scans on the source
  only; κ at init from the engine, not measured; U at its zero-shot value, not the gauge default; unmatched groups'
  zero-shot value A's global optimum.
- **Preconditions** per pair (`arm_d.blockers`, evaluated from the export): both variants' engine arms run; some
  stepped B group is converted; no converted group needs α̂; and the conversion is not vacuous: a one-sided paired t
  test (level 0.05, 2 df) sees d0 below b with power ≥ 0.95 when the conversion is right (`arm_d.power`). The power
  reads the quadratic model in log₂ lr with every converted group's curvature the global κ (stated: read as an upper
  bound on each), so the gain is κ Σ_h m_h²/2 over the conversion's moves m_h = log₂(c_B,h / b_h), against the paired
  sd √2σ, at r = σ/(κh²) = 0.05, the least noise the release's power table considers. A pair failing it is vacuous at
  any noise the release plans for.
- **Cost** (`plan.arm_d_cost`, `sweep.config_gpu_hours` at the proxy config, before extensions): 5 scan runs per
  stepped group on A and B, and on B (stepped groups + 4) × 3 + 7 more; the wall-clock on `plan.ARM_D_GPUS` GPUs, each
  scan step after the one before (A and B side by side), then B's runs, then d1's best. Per pair below.

<!-- arm (d) inputs: generated by `python -m experiments.demos.architecture_part --write`; do not edit -->

### gdn: dense (A) → gdn (B)

- Cannot fire: no group is converted (gated 12, unmatched 41, κ undetermined 7; first-step constants refused: first-step coefficients of normalize: an L2 norm).
- Runs 195 on dense, 499 on gdn: 10.5 GPU-h, wall-clock 1.9 h on 8 GPUs, before extensions.

| B group | A match | agreement | κ_A | κ_B | κ_A/κ_B | e_h/e_g | share | gates | moved (octaves) | U, or differences |
|---|---|---|---|---|---|---|---|---|---|---|
| `tok.weight` | tok.weight | exact key | 1929.26 | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of normalize: an L2 norm |
| `blocks.0.attn_norm.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.0.mixer.b_proj.weight, blocks.0.mixer.decay_bias, blocks.0.mixer.g_proj.weight, blocks.0.mixer.k_conv, blocks.0.mixer.q_conv, blocks.0.mixer.v_conv | — | unmatched: no candidate |
| `blocks.0.mixer.wq.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.0.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.0.mixer.q_conv` | — | — | — | undetermined [1] | — | — | 1 | blocks.0.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.0.mixer.wk.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.0.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.0.mixer.k_conv` | — | — | — | undetermined [1] | — | — | 1 | blocks.0.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.0.mixer.wv.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.0.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.0.mixer.v_conv` | — | — | — | undetermined [1] | — | — | 1 | blocks.0.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.0.mixer.b_proj.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.0.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.0.mixer.a_proj.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.0.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.0.mixer.decay_bias` | — | — | — | undetermined [1] | — | — | 1 | blocks.0.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.0.mixer.g_proj.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.0.mixer.b_proj.weight, blocks.0.mixer.decay_bias, blocks.0.mixer.k_conv, blocks.0.mixer.q_conv, blocks.0.mixer.v_conv | — | unmatched: no candidate |
| `blocks.0.mixer.wo.weight` | — | — | — | undetermined [1] | — | — | 1 |  | — | unmatched: no candidate |
| `blocks.0.mlp_norm.weight` | blocks.0.mlp_norm.weight | exact key | 11.9221 | undetermined [1] | — | 1 | 1 | blocks.0.mlp.w1.weight, blocks.0.mlp.w3.weight | — | gated: blocks.0.mlp.w1.weight, blocks.0.mlp.w3.weight |
| `blocks.0.mlp.w1.weight` | blocks.0.mlp.w1.weight | exact key | 3629.98 | undetermined [1] | — | 1 | 1 | blocks.0.mlp.w3.weight | — | gated: blocks.0.mlp.w3.weight |
| `blocks.0.mlp.w3.weight` | blocks.0.mlp.w3.weight | exact key | 3525.11 | undetermined [1] | — | 1 | 1 | blocks.0.mlp.w1.weight | — | gated: blocks.0.mlp.w1.weight |
| `blocks.0.mlp.w2.weight` | blocks.0.mlp.w2.weight | exact key | 5845.73 | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of normalize: an L2 norm |
| `blocks.1.attn_norm.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.1.mixer.b_proj.weight, blocks.1.mixer.decay_bias, blocks.1.mixer.g_proj.weight, blocks.1.mixer.k_conv, blocks.1.mixer.q_conv, blocks.1.mixer.v_conv | — | unmatched: no candidate |
| `blocks.1.mixer.wq.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.1.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.1.mixer.q_conv` | — | — | — | undetermined [1] | — | — | 1 | blocks.1.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.1.mixer.wk.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.1.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.1.mixer.k_conv` | — | — | — | undetermined [1] | — | — | 1 | blocks.1.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.1.mixer.wv.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.1.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.1.mixer.v_conv` | — | — | — | undetermined [1] | — | — | 1 | blocks.1.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.1.mixer.b_proj.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.1.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.1.mixer.a_proj.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.1.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.1.mixer.decay_bias` | — | — | — | undetermined [1] | — | — | 1 | blocks.1.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.1.mixer.g_proj.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.1.mixer.b_proj.weight, blocks.1.mixer.decay_bias, blocks.1.mixer.k_conv, blocks.1.mixer.q_conv, blocks.1.mixer.v_conv | — | unmatched: no candidate |
| `blocks.1.mixer.wo.weight` | — | — | — | undetermined [1] | — | — | 1 |  | — | unmatched: no candidate |
| `blocks.1.mlp_norm.weight` | blocks.1.mlp_norm.weight | exact key | 8.73393 | undetermined [1] | — | 1 | 1 | blocks.1.mlp.w1.weight, blocks.1.mlp.w3.weight | — | gated: blocks.1.mlp.w1.weight, blocks.1.mlp.w3.weight |
| `blocks.1.mlp.w1.weight` | blocks.1.mlp.w1.weight | exact key | 2658.85 | undetermined [1] | — | 1 | 1 | blocks.1.mlp.w3.weight | — | gated: blocks.1.mlp.w3.weight |
| `blocks.1.mlp.w3.weight` | blocks.1.mlp.w3.weight | exact key | 2582.88 | undetermined [1] | — | 1 | 1 | blocks.1.mlp.w1.weight | — | gated: blocks.1.mlp.w1.weight |
| `blocks.1.mlp.w2.weight` | blocks.1.mlp.w2.weight | exact key | 4283.23 | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of normalize: an L2 norm |
| `blocks.2.attn_norm.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.2.mixer.b_proj.weight, blocks.2.mixer.decay_bias, blocks.2.mixer.g_proj.weight, blocks.2.mixer.k_conv, blocks.2.mixer.q_conv, blocks.2.mixer.v_conv | — | unmatched: no candidate |
| `blocks.2.mixer.wq.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.2.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.2.mixer.q_conv` | — | — | — | undetermined [1] | — | — | 1 | blocks.2.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.2.mixer.wk.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.2.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.2.mixer.k_conv` | — | — | — | undetermined [1] | — | — | 1 | blocks.2.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.2.mixer.wv.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.2.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.2.mixer.v_conv` | — | — | — | undetermined [1] | — | — | 1 | blocks.2.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.2.mixer.b_proj.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.2.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.2.mixer.a_proj.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.2.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.2.mixer.decay_bias` | — | — | — | undetermined [1] | — | — | 1 | blocks.2.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.2.mixer.g_proj.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.2.mixer.b_proj.weight, blocks.2.mixer.decay_bias, blocks.2.mixer.k_conv, blocks.2.mixer.q_conv, blocks.2.mixer.v_conv | — | unmatched: no candidate |
| `blocks.2.mixer.wo.weight` | — | — | — | undetermined [1] | — | — | 1 |  | — | unmatched: no candidate |
| `blocks.2.mlp_norm.weight` | blocks.2.mlp_norm.weight | exact key | 6.97756 | undetermined [1] | — | 1 | 1 | blocks.2.mlp.w1.weight, blocks.2.mlp.w3.weight | — | gated: blocks.2.mlp.w1.weight, blocks.2.mlp.w3.weight |
| `blocks.2.mlp.w1.weight` | blocks.2.mlp.w1.weight | exact key | 2125.43 | undetermined [1] | — | 1 | 1 | blocks.2.mlp.w3.weight | — | gated: blocks.2.mlp.w3.weight |
| `blocks.2.mlp.w3.weight` | blocks.2.mlp.w3.weight | exact key | 2062.16 | undetermined [1] | — | 1 | 1 | blocks.2.mlp.w1.weight | — | gated: blocks.2.mlp.w1.weight |
| `blocks.2.mlp.w2.weight` | blocks.2.mlp.w2.weight | exact key | 3419.71 | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of normalize: an L2 norm |
| `blocks.3.attn_norm.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.3.mixer.wk.weight, blocks.3.mixer.wq.weight | — | unmatched: ambiguous at its exact key: sources ['blocks.0.attn_norm.weight', 'blocks.1.attn_norm.weight', 'blocks.2.attn_norm.weight', 'blocks.3.attn_norm.weight'] <-> targets ['blocks.3.attn_norm.weight'] |
| `blocks.3.mixer.wq.weight` | — | — | — | undetermined [1] | — | — | 1 |  | — | unmatched: ambiguous at its exact key: sources ['blocks.0.mixer.wq.weight', 'blocks.1.mixer.wq.weight', 'blocks.2.mixer.wq.weight', 'blocks.3.mixer.wq.weight'] <-> targets ['blocks.3.mixer.wq.weight'] |
| `blocks.3.mixer.wk.weight` | — | — | — | undetermined [1] | — | — | 1 |  | — | unmatched: ambiguous at its exact key: sources ['blocks.0.mixer.wk.weight', 'blocks.1.mixer.wk.weight', 'blocks.2.mixer.wk.weight', 'blocks.3.mixer.wk.weight'] <-> targets ['blocks.3.mixer.wk.weight'] |
| `blocks.3.mixer.wv.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.3.mixer.wk.weight, blocks.3.mixer.wq.weight | — | unmatched: ambiguous at its exact key: sources ['blocks.0.mixer.wv.weight', 'blocks.1.mixer.wv.weight', 'blocks.2.mixer.wv.weight', 'blocks.3.mixer.wv.weight'] <-> targets ['blocks.3.mixer.wv.weight'] |
| `blocks.3.mixer.wo.weight` | — | — | — | undetermined [1] | — | — | 1 |  | — | unmatched: ambiguous at its exact key: sources ['blocks.0.mixer.wo.weight', 'blocks.1.mixer.wo.weight', 'blocks.2.mixer.wo.weight', 'blocks.3.mixer.wo.weight'] <-> targets ['blocks.3.mixer.wo.weight'] |
| `blocks.3.mlp_norm.weight` | blocks.3.mlp_norm.weight | exact key | 5.86934 | undetermined [1] | — | 1 | 1 | blocks.3.mlp.w1.weight, blocks.3.mlp.w3.weight | — | gated: blocks.3.mlp.w1.weight, blocks.3.mlp.w3.weight |
| `blocks.3.mlp.w1.weight` | blocks.3.mlp.w1.weight | exact key | 1789.67 | undetermined [1] | — | 1 | 1 | blocks.3.mlp.w3.weight | — | gated: blocks.3.mlp.w3.weight |
| `blocks.3.mlp.w3.weight` | blocks.3.mlp.w3.weight | exact key | 1732.76 | undetermined [1] | — | 1 | 1 | blocks.3.mlp.w1.weight | — | gated: blocks.3.mlp.w1.weight |
| `blocks.3.mlp.w2.weight` | blocks.3.mlp.w2.weight | exact key | 2873.46 | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of normalize: an L2 norm |
| `norm.weight` | norm.weight | exact key | 12.7659 | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of normalize: an L2 norm |
| `out.weight` | out.weight | exact key | 27087.6 | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of normalize: an L2 norm |

- Unmatched A group `blocks.0.attn_norm.weight`: ambiguous at its exact key: sources ['blocks.0.attn_norm.weight', 'blocks.1.attn_norm.weight', 'blocks.2.attn_norm.weight', 'blocks.3.attn_norm.weight'] <-> targets ['blocks.3.attn_norm.weight']
- Unmatched A group `blocks.0.mixer.wq.weight`: ambiguous at its exact key: sources ['blocks.0.mixer.wq.weight', 'blocks.1.mixer.wq.weight', 'blocks.2.mixer.wq.weight', 'blocks.3.mixer.wq.weight'] <-> targets ['blocks.3.mixer.wq.weight']
- Unmatched A group `blocks.0.mixer.wk.weight`: ambiguous at its exact key: sources ['blocks.0.mixer.wk.weight', 'blocks.1.mixer.wk.weight', 'blocks.2.mixer.wk.weight', 'blocks.3.mixer.wk.weight'] <-> targets ['blocks.3.mixer.wk.weight']
- Unmatched A group `blocks.0.mixer.wv.weight`: ambiguous at its exact key: sources ['blocks.0.mixer.wv.weight', 'blocks.1.mixer.wv.weight', 'blocks.2.mixer.wv.weight', 'blocks.3.mixer.wv.weight'] <-> targets ['blocks.3.mixer.wv.weight']
- Unmatched A group `blocks.0.mixer.wo.weight`: ambiguous at its exact key: sources ['blocks.0.mixer.wo.weight', 'blocks.1.mixer.wo.weight', 'blocks.2.mixer.wo.weight', 'blocks.3.mixer.wo.weight'] <-> targets ['blocks.3.mixer.wo.weight']
- Unmatched A group `blocks.1.attn_norm.weight`: ambiguous at its exact key: sources ['blocks.0.attn_norm.weight', 'blocks.1.attn_norm.weight', 'blocks.2.attn_norm.weight', 'blocks.3.attn_norm.weight'] <-> targets ['blocks.3.attn_norm.weight']
- Unmatched A group `blocks.1.mixer.wq.weight`: ambiguous at its exact key: sources ['blocks.0.mixer.wq.weight', 'blocks.1.mixer.wq.weight', 'blocks.2.mixer.wq.weight', 'blocks.3.mixer.wq.weight'] <-> targets ['blocks.3.mixer.wq.weight']
- Unmatched A group `blocks.1.mixer.wk.weight`: ambiguous at its exact key: sources ['blocks.0.mixer.wk.weight', 'blocks.1.mixer.wk.weight', 'blocks.2.mixer.wk.weight', 'blocks.3.mixer.wk.weight'] <-> targets ['blocks.3.mixer.wk.weight']
- Unmatched A group `blocks.1.mixer.wv.weight`: ambiguous at its exact key: sources ['blocks.0.mixer.wv.weight', 'blocks.1.mixer.wv.weight', 'blocks.2.mixer.wv.weight', 'blocks.3.mixer.wv.weight'] <-> targets ['blocks.3.mixer.wv.weight']
- Unmatched A group `blocks.1.mixer.wo.weight`: ambiguous at its exact key: sources ['blocks.0.mixer.wo.weight', 'blocks.1.mixer.wo.weight', 'blocks.2.mixer.wo.weight', 'blocks.3.mixer.wo.weight'] <-> targets ['blocks.3.mixer.wo.weight']
- Unmatched A group `blocks.2.attn_norm.weight`: ambiguous at its exact key: sources ['blocks.0.attn_norm.weight', 'blocks.1.attn_norm.weight', 'blocks.2.attn_norm.weight', 'blocks.3.attn_norm.weight'] <-> targets ['blocks.3.attn_norm.weight']
- Unmatched A group `blocks.2.mixer.wq.weight`: ambiguous at its exact key: sources ['blocks.0.mixer.wq.weight', 'blocks.1.mixer.wq.weight', 'blocks.2.mixer.wq.weight', 'blocks.3.mixer.wq.weight'] <-> targets ['blocks.3.mixer.wq.weight']
- Unmatched A group `blocks.2.mixer.wk.weight`: ambiguous at its exact key: sources ['blocks.0.mixer.wk.weight', 'blocks.1.mixer.wk.weight', 'blocks.2.mixer.wk.weight', 'blocks.3.mixer.wk.weight'] <-> targets ['blocks.3.mixer.wk.weight']
- Unmatched A group `blocks.2.mixer.wv.weight`: ambiguous at its exact key: sources ['blocks.0.mixer.wv.weight', 'blocks.1.mixer.wv.weight', 'blocks.2.mixer.wv.weight', 'blocks.3.mixer.wv.weight'] <-> targets ['blocks.3.mixer.wv.weight']
- Unmatched A group `blocks.2.mixer.wo.weight`: ambiguous at its exact key: sources ['blocks.0.mixer.wo.weight', 'blocks.1.mixer.wo.weight', 'blocks.2.mixer.wo.weight', 'blocks.3.mixer.wo.weight'] <-> targets ['blocks.3.mixer.wo.weight']
- Unmatched A group `blocks.3.attn_norm.weight`: ambiguous at its exact key: sources ['blocks.0.attn_norm.weight', 'blocks.1.attn_norm.weight', 'blocks.2.attn_norm.weight', 'blocks.3.attn_norm.weight'] <-> targets ['blocks.3.attn_norm.weight']
- Unmatched A group `blocks.3.mixer.wq.weight`: ambiguous at its exact key: sources ['blocks.0.mixer.wq.weight', 'blocks.1.mixer.wq.weight', 'blocks.2.mixer.wq.weight', 'blocks.3.mixer.wq.weight'] <-> targets ['blocks.3.mixer.wq.weight']
- Unmatched A group `blocks.3.mixer.wk.weight`: ambiguous at its exact key: sources ['blocks.0.mixer.wk.weight', 'blocks.1.mixer.wk.weight', 'blocks.2.mixer.wk.weight', 'blocks.3.mixer.wk.weight'] <-> targets ['blocks.3.mixer.wk.weight']
- Unmatched A group `blocks.3.mixer.wv.weight`: ambiguous at its exact key: sources ['blocks.0.mixer.wv.weight', 'blocks.1.mixer.wv.weight', 'blocks.2.mixer.wv.weight', 'blocks.3.mixer.wv.weight'] <-> targets ['blocks.3.mixer.wv.weight']
- Unmatched A group `blocks.3.mixer.wo.weight`: ambiguous at its exact key: sources ['blocks.0.mixer.wo.weight', 'blocks.1.mixer.wo.weight', 'blocks.2.mixer.wo.weight', 'blocks.3.mixer.wo.weight'] <-> targets ['blocks.3.mixer.wo.weight']
- target write without a structural counterpart: stream:ancestors:-;outputs:1:write{act[0]=bounded_decay,act[0]=sigmoid,act[0]=sigmoid,act[0]=silu,act[0]=silu,act[0]=silu,delta_rule[0],delta_rule[1],delta_rule[2],delta_rule[3],delta_rule[4],mul[0],mul[1]}
- Stated: kappa at init, data law, independent tokens and targets, normalisation statistic at its mean, independent score rows, masked-row effects unconfirmed, first-step coherence ratios, first-step betas
- [1] first-step constants refused: first-step coefficients of normalize: an L2 norm

### kda: dense (A) → kda (B)

- Cannot fire: no group is converted (gated 12, unmatched 44, κ undetermined 7; first-step constants refused: first-step coefficients of normalize: an L2 norm).
- Runs 195 on dense, 523 on kda: 10.9 GPU-h, wall-clock 2.0 h on 8 GPUs, before extensions.

| B group | A match | agreement | κ_A | κ_B | κ_A/κ_B | e_h/e_g | share | gates | moved (octaves) | U, or differences |
|---|---|---|---|---|---|---|---|---|---|---|
| `tok.weight` | tok.weight | exact key | 1929.26 | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of normalize: an L2 norm |
| `blocks.0.attn_norm.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.0.mixer.b_proj.weight, blocks.0.mixer.decay_bias, blocks.0.mixer.g_proj.weight, blocks.0.mixer.k_conv, blocks.0.mixer.q_conv, blocks.0.mixer.v_conv | — | unmatched: no candidate |
| `blocks.0.mixer.wq.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.0.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.0.mixer.q_conv` | — | — | — | undetermined [1] | — | — | 1 | blocks.0.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.0.mixer.wk.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.0.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.0.mixer.k_conv` | — | — | — | undetermined [1] | — | — | 1 | blocks.0.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.0.mixer.wv.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.0.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.0.mixer.v_conv` | — | — | — | undetermined [1] | — | — | 1 | blocks.0.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.0.mixer.b_proj.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.0.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.0.mixer.f_down.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.0.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.0.mixer.f_up.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.0.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.0.mixer.decay_bias` | — | — | — | undetermined [1] | — | — | 1 | blocks.0.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.0.mixer.g_proj.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.0.mixer.b_proj.weight, blocks.0.mixer.decay_bias, blocks.0.mixer.k_conv, blocks.0.mixer.q_conv, blocks.0.mixer.v_conv | — | unmatched: no candidate |
| `blocks.0.mixer.wo.weight` | — | — | — | undetermined [1] | — | — | 1 |  | — | unmatched: no candidate |
| `blocks.0.mlp_norm.weight` | blocks.0.mlp_norm.weight | exact key | 11.9221 | undetermined [1] | — | 1 | 1 | blocks.0.mlp.w1.weight, blocks.0.mlp.w3.weight | — | gated: blocks.0.mlp.w1.weight, blocks.0.mlp.w3.weight |
| `blocks.0.mlp.w1.weight` | blocks.0.mlp.w1.weight | exact key | 3629.98 | undetermined [1] | — | 1 | 1 | blocks.0.mlp.w3.weight | — | gated: blocks.0.mlp.w3.weight |
| `blocks.0.mlp.w3.weight` | blocks.0.mlp.w3.weight | exact key | 3525.11 | undetermined [1] | — | 1 | 1 | blocks.0.mlp.w1.weight | — | gated: blocks.0.mlp.w1.weight |
| `blocks.0.mlp.w2.weight` | blocks.0.mlp.w2.weight | exact key | 5845.73 | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of normalize: an L2 norm |
| `blocks.1.attn_norm.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.1.mixer.b_proj.weight, blocks.1.mixer.decay_bias, blocks.1.mixer.g_proj.weight, blocks.1.mixer.k_conv, blocks.1.mixer.q_conv, blocks.1.mixer.v_conv | — | unmatched: no candidate |
| `blocks.1.mixer.wq.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.1.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.1.mixer.q_conv` | — | — | — | undetermined [1] | — | — | 1 | blocks.1.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.1.mixer.wk.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.1.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.1.mixer.k_conv` | — | — | — | undetermined [1] | — | — | 1 | blocks.1.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.1.mixer.wv.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.1.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.1.mixer.v_conv` | — | — | — | undetermined [1] | — | — | 1 | blocks.1.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.1.mixer.b_proj.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.1.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.1.mixer.f_down.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.1.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.1.mixer.f_up.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.1.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.1.mixer.decay_bias` | — | — | — | undetermined [1] | — | — | 1 | blocks.1.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.1.mixer.g_proj.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.1.mixer.b_proj.weight, blocks.1.mixer.decay_bias, blocks.1.mixer.k_conv, blocks.1.mixer.q_conv, blocks.1.mixer.v_conv | — | unmatched: no candidate |
| `blocks.1.mixer.wo.weight` | — | — | — | undetermined [1] | — | — | 1 |  | — | unmatched: no candidate |
| `blocks.1.mlp_norm.weight` | blocks.1.mlp_norm.weight | exact key | 8.73393 | undetermined [1] | — | 1 | 1 | blocks.1.mlp.w1.weight, blocks.1.mlp.w3.weight | — | gated: blocks.1.mlp.w1.weight, blocks.1.mlp.w3.weight |
| `blocks.1.mlp.w1.weight` | blocks.1.mlp.w1.weight | exact key | 2658.85 | undetermined [1] | — | 1 | 1 | blocks.1.mlp.w3.weight | — | gated: blocks.1.mlp.w3.weight |
| `blocks.1.mlp.w3.weight` | blocks.1.mlp.w3.weight | exact key | 2582.88 | undetermined [1] | — | 1 | 1 | blocks.1.mlp.w1.weight | — | gated: blocks.1.mlp.w1.weight |
| `blocks.1.mlp.w2.weight` | blocks.1.mlp.w2.weight | exact key | 4283.23 | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of normalize: an L2 norm |
| `blocks.2.attn_norm.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.2.mixer.b_proj.weight, blocks.2.mixer.decay_bias, blocks.2.mixer.g_proj.weight, blocks.2.mixer.k_conv, blocks.2.mixer.q_conv, blocks.2.mixer.v_conv | — | unmatched: no candidate |
| `blocks.2.mixer.wq.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.2.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.2.mixer.q_conv` | — | — | — | undetermined [1] | — | — | 1 | blocks.2.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.2.mixer.wk.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.2.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.2.mixer.k_conv` | — | — | — | undetermined [1] | — | — | 1 | blocks.2.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.2.mixer.wv.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.2.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.2.mixer.v_conv` | — | — | — | undetermined [1] | — | — | 1 | blocks.2.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.2.mixer.b_proj.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.2.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.2.mixer.f_down.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.2.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.2.mixer.f_up.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.2.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.2.mixer.decay_bias` | — | — | — | undetermined [1] | — | — | 1 | blocks.2.mixer.g_proj.weight | — | unmatched: no candidate |
| `blocks.2.mixer.g_proj.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.2.mixer.b_proj.weight, blocks.2.mixer.decay_bias, blocks.2.mixer.k_conv, blocks.2.mixer.q_conv, blocks.2.mixer.v_conv | — | unmatched: no candidate |
| `blocks.2.mixer.wo.weight` | — | — | — | undetermined [1] | — | — | 1 |  | — | unmatched: no candidate |
| `blocks.2.mlp_norm.weight` | blocks.2.mlp_norm.weight | exact key | 6.97756 | undetermined [1] | — | 1 | 1 | blocks.2.mlp.w1.weight, blocks.2.mlp.w3.weight | — | gated: blocks.2.mlp.w1.weight, blocks.2.mlp.w3.weight |
| `blocks.2.mlp.w1.weight` | blocks.2.mlp.w1.weight | exact key | 2125.43 | undetermined [1] | — | 1 | 1 | blocks.2.mlp.w3.weight | — | gated: blocks.2.mlp.w3.weight |
| `blocks.2.mlp.w3.weight` | blocks.2.mlp.w3.weight | exact key | 2062.16 | undetermined [1] | — | 1 | 1 | blocks.2.mlp.w1.weight | — | gated: blocks.2.mlp.w1.weight |
| `blocks.2.mlp.w2.weight` | blocks.2.mlp.w2.weight | exact key | 3419.71 | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of normalize: an L2 norm |
| `blocks.3.attn_norm.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.3.mixer.wk.weight, blocks.3.mixer.wq.weight | — | unmatched: ambiguous at its exact key: sources ['blocks.0.attn_norm.weight', 'blocks.1.attn_norm.weight', 'blocks.2.attn_norm.weight', 'blocks.3.attn_norm.weight'] <-> targets ['blocks.3.attn_norm.weight'] |
| `blocks.3.mixer.wq.weight` | — | — | — | undetermined [1] | — | — | 1 |  | — | unmatched: ambiguous at its exact key: sources ['blocks.0.mixer.wq.weight', 'blocks.1.mixer.wq.weight', 'blocks.2.mixer.wq.weight', 'blocks.3.mixer.wq.weight'] <-> targets ['blocks.3.mixer.wq.weight'] |
| `blocks.3.mixer.wk.weight` | — | — | — | undetermined [1] | — | — | 1 |  | — | unmatched: ambiguous at its exact key: sources ['blocks.0.mixer.wk.weight', 'blocks.1.mixer.wk.weight', 'blocks.2.mixer.wk.weight', 'blocks.3.mixer.wk.weight'] <-> targets ['blocks.3.mixer.wk.weight'] |
| `blocks.3.mixer.wv.weight` | — | — | — | undetermined [1] | — | — | 1 | blocks.3.mixer.wk.weight, blocks.3.mixer.wq.weight | — | unmatched: ambiguous at its exact key: sources ['blocks.0.mixer.wv.weight', 'blocks.1.mixer.wv.weight', 'blocks.2.mixer.wv.weight', 'blocks.3.mixer.wv.weight'] <-> targets ['blocks.3.mixer.wv.weight'] |
| `blocks.3.mixer.wo.weight` | — | — | — | undetermined [1] | — | — | 1 |  | — | unmatched: ambiguous at its exact key: sources ['blocks.0.mixer.wo.weight', 'blocks.1.mixer.wo.weight', 'blocks.2.mixer.wo.weight', 'blocks.3.mixer.wo.weight'] <-> targets ['blocks.3.mixer.wo.weight'] |
| `blocks.3.mlp_norm.weight` | blocks.3.mlp_norm.weight | exact key | 5.86934 | undetermined [1] | — | 1 | 1 | blocks.3.mlp.w1.weight, blocks.3.mlp.w3.weight | — | gated: blocks.3.mlp.w1.weight, blocks.3.mlp.w3.weight |
| `blocks.3.mlp.w1.weight` | blocks.3.mlp.w1.weight | exact key | 1789.67 | undetermined [1] | — | 1 | 1 | blocks.3.mlp.w3.weight | — | gated: blocks.3.mlp.w3.weight |
| `blocks.3.mlp.w3.weight` | blocks.3.mlp.w3.weight | exact key | 1732.76 | undetermined [1] | — | 1 | 1 | blocks.3.mlp.w1.weight | — | gated: blocks.3.mlp.w1.weight |
| `blocks.3.mlp.w2.weight` | blocks.3.mlp.w2.weight | exact key | 2873.46 | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of normalize: an L2 norm |
| `norm.weight` | norm.weight | exact key | 12.7659 | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of normalize: an L2 norm |
| `out.weight` | out.weight | exact key | 27087.6 | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of normalize: an L2 norm |

- Unmatched A group `blocks.0.attn_norm.weight`: ambiguous at its exact key: sources ['blocks.0.attn_norm.weight', 'blocks.1.attn_norm.weight', 'blocks.2.attn_norm.weight', 'blocks.3.attn_norm.weight'] <-> targets ['blocks.3.attn_norm.weight']
- Unmatched A group `blocks.0.mixer.wq.weight`: ambiguous at its exact key: sources ['blocks.0.mixer.wq.weight', 'blocks.1.mixer.wq.weight', 'blocks.2.mixer.wq.weight', 'blocks.3.mixer.wq.weight'] <-> targets ['blocks.3.mixer.wq.weight']
- Unmatched A group `blocks.0.mixer.wk.weight`: ambiguous at its exact key: sources ['blocks.0.mixer.wk.weight', 'blocks.1.mixer.wk.weight', 'blocks.2.mixer.wk.weight', 'blocks.3.mixer.wk.weight'] <-> targets ['blocks.3.mixer.wk.weight']
- Unmatched A group `blocks.0.mixer.wv.weight`: ambiguous at its exact key: sources ['blocks.0.mixer.wv.weight', 'blocks.1.mixer.wv.weight', 'blocks.2.mixer.wv.weight', 'blocks.3.mixer.wv.weight'] <-> targets ['blocks.3.mixer.wv.weight']
- Unmatched A group `blocks.0.mixer.wo.weight`: ambiguous at its exact key: sources ['blocks.0.mixer.wo.weight', 'blocks.1.mixer.wo.weight', 'blocks.2.mixer.wo.weight', 'blocks.3.mixer.wo.weight'] <-> targets ['blocks.3.mixer.wo.weight']
- Unmatched A group `blocks.1.attn_norm.weight`: ambiguous at its exact key: sources ['blocks.0.attn_norm.weight', 'blocks.1.attn_norm.weight', 'blocks.2.attn_norm.weight', 'blocks.3.attn_norm.weight'] <-> targets ['blocks.3.attn_norm.weight']
- Unmatched A group `blocks.1.mixer.wq.weight`: ambiguous at its exact key: sources ['blocks.0.mixer.wq.weight', 'blocks.1.mixer.wq.weight', 'blocks.2.mixer.wq.weight', 'blocks.3.mixer.wq.weight'] <-> targets ['blocks.3.mixer.wq.weight']
- Unmatched A group `blocks.1.mixer.wk.weight`: ambiguous at its exact key: sources ['blocks.0.mixer.wk.weight', 'blocks.1.mixer.wk.weight', 'blocks.2.mixer.wk.weight', 'blocks.3.mixer.wk.weight'] <-> targets ['blocks.3.mixer.wk.weight']
- Unmatched A group `blocks.1.mixer.wv.weight`: ambiguous at its exact key: sources ['blocks.0.mixer.wv.weight', 'blocks.1.mixer.wv.weight', 'blocks.2.mixer.wv.weight', 'blocks.3.mixer.wv.weight'] <-> targets ['blocks.3.mixer.wv.weight']
- Unmatched A group `blocks.1.mixer.wo.weight`: ambiguous at its exact key: sources ['blocks.0.mixer.wo.weight', 'blocks.1.mixer.wo.weight', 'blocks.2.mixer.wo.weight', 'blocks.3.mixer.wo.weight'] <-> targets ['blocks.3.mixer.wo.weight']
- Unmatched A group `blocks.2.attn_norm.weight`: ambiguous at its exact key: sources ['blocks.0.attn_norm.weight', 'blocks.1.attn_norm.weight', 'blocks.2.attn_norm.weight', 'blocks.3.attn_norm.weight'] <-> targets ['blocks.3.attn_norm.weight']
- Unmatched A group `blocks.2.mixer.wq.weight`: ambiguous at its exact key: sources ['blocks.0.mixer.wq.weight', 'blocks.1.mixer.wq.weight', 'blocks.2.mixer.wq.weight', 'blocks.3.mixer.wq.weight'] <-> targets ['blocks.3.mixer.wq.weight']
- Unmatched A group `blocks.2.mixer.wk.weight`: ambiguous at its exact key: sources ['blocks.0.mixer.wk.weight', 'blocks.1.mixer.wk.weight', 'blocks.2.mixer.wk.weight', 'blocks.3.mixer.wk.weight'] <-> targets ['blocks.3.mixer.wk.weight']
- Unmatched A group `blocks.2.mixer.wv.weight`: ambiguous at its exact key: sources ['blocks.0.mixer.wv.weight', 'blocks.1.mixer.wv.weight', 'blocks.2.mixer.wv.weight', 'blocks.3.mixer.wv.weight'] <-> targets ['blocks.3.mixer.wv.weight']
- Unmatched A group `blocks.2.mixer.wo.weight`: ambiguous at its exact key: sources ['blocks.0.mixer.wo.weight', 'blocks.1.mixer.wo.weight', 'blocks.2.mixer.wo.weight', 'blocks.3.mixer.wo.weight'] <-> targets ['blocks.3.mixer.wo.weight']
- Unmatched A group `blocks.3.attn_norm.weight`: ambiguous at its exact key: sources ['blocks.0.attn_norm.weight', 'blocks.1.attn_norm.weight', 'blocks.2.attn_norm.weight', 'blocks.3.attn_norm.weight'] <-> targets ['blocks.3.attn_norm.weight']
- Unmatched A group `blocks.3.mixer.wq.weight`: ambiguous at its exact key: sources ['blocks.0.mixer.wq.weight', 'blocks.1.mixer.wq.weight', 'blocks.2.mixer.wq.weight', 'blocks.3.mixer.wq.weight'] <-> targets ['blocks.3.mixer.wq.weight']
- Unmatched A group `blocks.3.mixer.wk.weight`: ambiguous at its exact key: sources ['blocks.0.mixer.wk.weight', 'blocks.1.mixer.wk.weight', 'blocks.2.mixer.wk.weight', 'blocks.3.mixer.wk.weight'] <-> targets ['blocks.3.mixer.wk.weight']
- Unmatched A group `blocks.3.mixer.wv.weight`: ambiguous at its exact key: sources ['blocks.0.mixer.wv.weight', 'blocks.1.mixer.wv.weight', 'blocks.2.mixer.wv.weight', 'blocks.3.mixer.wv.weight'] <-> targets ['blocks.3.mixer.wv.weight']
- Unmatched A group `blocks.3.mixer.wo.weight`: ambiguous at its exact key: sources ['blocks.0.mixer.wo.weight', 'blocks.1.mixer.wo.weight', 'blocks.2.mixer.wo.weight', 'blocks.3.mixer.wo.weight'] <-> targets ['blocks.3.mixer.wo.weight']
- target write without a structural counterpart: stream:ancestors:-;outputs:1:write{act[0]=bounded_decay,act[0]=sigmoid,act[0]=sigmoid,act[0]=silu,act[0]=silu,act[0]=silu,delta_rule[0],delta_rule[1],delta_rule[2],delta_rule[3],delta_rule[4],mul[0],mul[1]}
- Stated: kappa at init, data law, independent tokens and targets, normalisation statistic at its mean, independent score rows, masked-row effects unconfirmed, first-step coherence ratios, first-step betas
- [1] first-step constants refused: first-step coefficients of normalize: an L2 norm

<!-- /arm (d) inputs -->

## Predictions

<!-- predictions: generated by `python -m experiments.demos.predictions --write`; do not edit -->

τ = 0.08333 octaves per doubling (`verdicts.drift_tolerance` over log₂(2048/256) doublings).

### gdn: dense (A) → gdn (B)

- Engine rule diff over the parameters both have (same name, same module): 0 of 27 differ; only in A: 12, only in B: 33.
  - only in A: `blocks.*.mixer.wk.weight`: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
  - only in A: `blocks.*.mixer.wo.weight`: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
  - only in A: `blocks.*.mixer.wq.weight`: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
  - only in A: `blocks.*.mixer.wv.weight`: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
  - only in B: `blocks.*.mixer.a_proj.weight`: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
  - only in B: `blocks.*.mixer.b_proj.weight`: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
  - only in B: `blocks.*.mixer.decay_bias`: init_std 1, lr B^(1/2) D^(-1/2), eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2)
  - only in B: `blocks.*.mixer.g_proj.weight`: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
  - only in B: `blocks.*.mixer.k_conv`: init_std 1, lr B^(1/2) D^(-1/2), eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2)
  - only in B: `blocks.*.mixer.q_conv`: init_std 1, lr B^(1/2) D^(-1/2), eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2)
  - only in B: `blocks.*.mixer.v_conv`: init_std 1, lr B^(1/2) D^(-1/2), eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2)
  - only in B: `blocks.*.mixer.wk.weight`: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
  - only in B: `blocks.*.mixer.wo.weight`: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
  - only in B: `blocks.*.mixer.wq.weight`: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
  - only in B: `blocks.*.mixer.wv.weight`: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
- Cross-architecture (B at A's proxy base lr): no engine prediction (the engine leaves the O(1) base constants open); measured and reported ("Statistics").

### kda: dense (A) → kda (B)

- Engine rule diff over the parameters both have (same name, same module): 0 of 27 differ; only in A: 12, only in B: 36.
  - only in A: `blocks.*.mixer.wk.weight`: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
  - only in A: `blocks.*.mixer.wo.weight`: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
  - only in A: `blocks.*.mixer.wq.weight`: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
  - only in A: `blocks.*.mixer.wv.weight`: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
  - only in B: `blocks.*.mixer.b_proj.weight`: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
  - only in B: `blocks.*.mixer.decay_bias`: init_std 1, lr B^(1/2) D^(-1/2), eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2)
  - only in B: `blocks.*.mixer.f_down.weight`: init_std n^-1, lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2), weight_decay B^(1/2) D^(-1/2) n
  - only in B: `blocks.*.mixer.f_up.weight`: init_std 1, lr B^(1/2) D^(-1/2), eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2)
  - only in B: `blocks.*.mixer.g_proj.weight`: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
  - only in B: `blocks.*.mixer.k_conv`: init_std 1, lr B^(1/2) D^(-1/2), eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2)
  - only in B: `blocks.*.mixer.q_conv`: init_std 1, lr B^(1/2) D^(-1/2), eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2)
  - only in B: `blocks.*.mixer.v_conv`: init_std 1, lr B^(1/2) D^(-1/2), eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2)
  - only in B: `blocks.*.mixer.wk.weight`: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
  - only in B: `blocks.*.mixer.wo.weight`: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
  - only in B: `blocks.*.mixer.wq.weight`: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
  - only in B: `blocks.*.mixer.wv.weight`: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
- Cross-architecture (B at A's proxy base lr): no engine prediction (the engine leaves the O(1) base constants open); measured and reported ("Statistics").

### Width transfer, per variant

| variant | stated | arm | axis | predicted optimum drift | slope interval | mismatched updates | engine factors (unread) |
|---|---|---|---|---|---|---|---|
| dense | 29 | Engine | width | fixed (within ±τ) | | | |
| dense | | SP | width | falls | [-1, 0] | `blocks.0.mixer.wk.weight` 1, `blocks.0.mixer.wo.weight` 1, `blocks.0.mixer.wq.weight` 1, `blocks.0.mixer.wv.weight` 1, `blocks.0.mlp.w1.weight` 1, `blocks.0.mlp.w2.weight` 1, `blocks.0.mlp.w3.weight` 1, `blocks.1.mixer.wk.weight` 1, `blocks.1.mixer.wo.weight` 1, `blocks.1.mixer.wq.weight` 1, `blocks.1.mixer.wv.weight` 1, `blocks.1.mlp.w1.weight` 1, `blocks.1.mlp.w2.weight` 1, `blocks.1.mlp.w3.weight` 1, `blocks.2.mixer.wk.weight` 1, `blocks.2.mixer.wo.weight` 1, `blocks.2.mixer.wq.weight` 1, `blocks.2.mixer.wv.weight` 1, `blocks.2.mlp.w1.weight` 1, `blocks.2.mlp.w2.weight` 1, `blocks.2.mlp.w3.weight` 1, `blocks.3.mixer.wk.weight` 1, `blocks.3.mixer.wo.weight` 1, `blocks.3.mixer.wq.weight` 1, `blocks.3.mixer.wv.weight` 1, `blocks.3.mlp.w1.weight` 1, `blocks.3.mlp.w2.weight` 1, `blocks.3.mlp.w3.weight` 1, `out.weight` 1 |  |
| dense | | μP | width | none | [0, 0] |  |  |
| gdn | 29 | Engine | width | fixed (within ±τ) | | | |
| gdn | | SP | width | falls | [-1, 0] | `blocks.0.mixer.a_proj.weight` 1, `blocks.0.mixer.b_proj.weight` 1, `blocks.0.mixer.g_proj.weight` 1, `blocks.0.mixer.wk.weight` 1, `blocks.0.mixer.wo.weight` 1, `blocks.0.mixer.wq.weight` 1, `blocks.0.mixer.wv.weight` 1, `blocks.0.mlp.w1.weight` 1, `blocks.0.mlp.w2.weight` 1, `blocks.0.mlp.w3.weight` 1, `blocks.1.mixer.a_proj.weight` 1, `blocks.1.mixer.b_proj.weight` 1, `blocks.1.mixer.g_proj.weight` 1, `blocks.1.mixer.wk.weight` 1, `blocks.1.mixer.wo.weight` 1, `blocks.1.mixer.wq.weight` 1, `blocks.1.mixer.wv.weight` 1, `blocks.1.mlp.w1.weight` 1, `blocks.1.mlp.w2.weight` 1, `blocks.1.mlp.w3.weight` 1, `blocks.2.mixer.a_proj.weight` 1, `blocks.2.mixer.b_proj.weight` 1, `blocks.2.mixer.g_proj.weight` 1, `blocks.2.mixer.wk.weight` 1, `blocks.2.mixer.wo.weight` 1, `blocks.2.mixer.wq.weight` 1, `blocks.2.mixer.wv.weight` 1, `blocks.2.mlp.w1.weight` 1, `blocks.2.mlp.w2.weight` 1, `blocks.2.mlp.w3.weight` 1, `blocks.3.mixer.wk.weight` 1, `blocks.3.mixer.wo.weight` 1, `blocks.3.mixer.wq.weight` 1, `blocks.3.mixer.wv.weight` 1, `blocks.3.mlp.w1.weight` 1, `blocks.3.mlp.w2.weight` 1, `blocks.3.mlp.w3.weight` 1, `out.weight` 1 |  |
| gdn | | μP | width | none | [0, 0] |  |  |
| kda | 32 | Engine | width | fixed (within ±τ) | | | |
| kda | | SP | width | falls | [-1, 0] | `blocks.0.mixer.b_proj.weight` 1, `blocks.0.mixer.f_down.weight` 1, `blocks.0.mixer.g_proj.weight` 1, `blocks.0.mixer.wk.weight` 1, `blocks.0.mixer.wo.weight` 1, `blocks.0.mixer.wq.weight` 1, `blocks.0.mixer.wv.weight` 1, `blocks.0.mlp.w1.weight` 1, `blocks.0.mlp.w2.weight` 1, `blocks.0.mlp.w3.weight` 1, `blocks.1.mixer.b_proj.weight` 1, `blocks.1.mixer.f_down.weight` 1, `blocks.1.mixer.g_proj.weight` 1, `blocks.1.mixer.wk.weight` 1, `blocks.1.mixer.wo.weight` 1, `blocks.1.mixer.wq.weight` 1, `blocks.1.mixer.wv.weight` 1, `blocks.1.mlp.w1.weight` 1, `blocks.1.mlp.w2.weight` 1, `blocks.1.mlp.w3.weight` 1, `blocks.2.mixer.b_proj.weight` 1, `blocks.2.mixer.f_down.weight` 1, `blocks.2.mixer.g_proj.weight` 1, `blocks.2.mixer.wk.weight` 1, `blocks.2.mixer.wo.weight` 1, `blocks.2.mixer.wq.weight` 1, `blocks.2.mixer.wv.weight` 1, `blocks.2.mlp.w1.weight` 1, `blocks.2.mlp.w2.weight` 1, `blocks.2.mlp.w3.weight` 1, `blocks.3.mixer.wk.weight` 1, `blocks.3.mixer.wo.weight` 1, `blocks.3.mixer.wq.weight` 1, `blocks.3.mixer.wv.weight` 1, `blocks.3.mlp.w1.weight` 1, `blocks.3.mlp.w2.weight` 1, `blocks.3.mlp.w3.weight` 1, `out.weight` 1 |  |
| kda | | μP | width | none | [0, 0] |  |  |

<!-- /predictions -->

## Compute

`python -m experiments.demos.plan cost --seeds N ...` prints the planned GPU-hours per architecture and phase at N
compared seeds per gated cell (`sweep.config_gpu_hours`'s FLOP model at its assumed MFU, H100 bf16 peak 989 TF/s, 15%
contingency) and their cost at $2 and $1.5 per GPU-hour, before divergences; the EMA's second final evaluation (10·2²⁰
tokens forward, ≈ 2.5% of a run's training FLOPs) is not counted. The smoke phase measures the MFU (`plan mfu`); the
delta mixers' chunked scan runs small matmuls in a Python loop over tiles, so its MFU may fall well below the assumed
one. Running it: `vast/README.md`.

Worst case before extensions (every gated cell runs to the last look, as under the null; an extended block adds lrs) and the cubic law's expected count at half the registered noise (16, "Seeds"); at the registered noise the expectation is 36.5 seeds, close to the worst case:

```
40 compared seeds (Engine, SP), 3 (μP):

| variant | smoke | P | Px | W1 | Wx | W2 | X | D | total |
|---|---|---|---|---|---|---|---|---|---|
| dense | 0.0 | 0.8 | 0.2 | 5.6 | 4.8 | 164.6 | 0.0 | 0.0 | 176.0 |
| gdn | 0.0 | 0.8 | 0.2 | 6.0 | 5.1 | 176.1 | 2.4 | 0.0 | 190.6 |
| kda | 0.0 | 0.8 | 0.2 | 6.0 | 5.1 | 176.6 | 2.4 | 0.0 | 191.1 |

Total 558 GPU-h; with 15% contingency 641 GPU-h: $1,283 at $2 and $962 at $1.5 per GPU-hour. TOKENS 2^27. MFU assumed (`sweep._assumed_mfu`, H100 peak 9.89e+14 FLOP/s) until the smoke phase measures it.

Arm (d), phase D (`arm_d_cost`; counted only where the pair can fire): gdn 10.5 GPU-h, 1.9 h wall-clock on 8 GPUs (cannot fire); kda 10.9 GPU-h, 2.0 h wall-clock on 8 GPUs (cannot fire).

16 compared seeds (Engine, SP), 3 (μP):

| variant | smoke | P | Px | W1 | Wx | W2 | X | D | total |
|---|---|---|---|---|---|---|---|---|---|
| dense | 0.0 | 0.8 | 0.2 | 5.6 | 4.8 | 68.9 | 0.0 | 0.0 | 80.2 |
| gdn | 0.0 | 0.8 | 0.2 | 6.0 | 5.1 | 73.7 | 2.4 | 0.0 | 88.2 |
| kda | 0.0 | 0.8 | 0.2 | 6.0 | 5.1 | 73.9 | 2.4 | 0.0 | 88.5 |

Total 257 GPU-h; with 15% contingency 296 GPU-h: $591 at $2 and $443 at $1.5 per GPU-hour. TOKENS 2^27. MFU assumed (`sweep._assumed_mfu`, H100 peak 9.89e+14 FLOP/s) until the smoke phase measures it.

Arm (d), phase D (`arm_d_cost`; counted only where the pair can fire): gdn 10.5 GPU-h, 1.9 h wall-clock on 8 GPUs (cannot fire); kda 10.9 GPU-h, 2.0 h wall-clock on 8 GPUs (cannot fire).
```

## Change log

- 2026-11-12: registered.
- 2026-11-12, before any run: arm (d) across each pair registered, κ at init from `cross_arch.architecture_part`
  (task 134), on per-group optima of both variants; not run until its preconditions hold.
- 2026-11-13, before any run: depth fixed at 4 and untraced (the engine traces width and the ablation axis only);
  TOKENS 2²⁸ → 2²⁷; compared seeds 16 → 40 (Engine, SP), μP 3 and descriptive (the owner's budget); edge optima
  extended up to 3 times, then "beyond grid"; μP's proxy runs are SP's; X drops seed 1; the headline comparison
  added; refused variants have no runs; the predictions generated and frozen.
- 2026-11-13, before any run: arm (d)'s inputs frozen (`arm_d_inputs.json`, generated block), its conversion and
  verdict committed (`arm_d.py`), a per-group lr in the runner (`RunConfig.group_lr`) and phase D; no registered pair can
  fire (qk_norm vacuous, decay unconverted, granularity pending task 132's depth-4 derivation and #235's route step).
- 2026-11-13, before any run, the owner's new scope: the QK-norm, decay and granularity pairs replaced by three
  architectures (dense, 3:1 GDN and KDA hybrids) and the cross-architecture headline (the Engine's base lr tuned once on
  dense, Δ = κ_lcb h²/8 non-inferiority against SP / μP tuned per condition); X now runs only the hybrids' Engine at
  dense's optimum; compared seeds run in O'Brien–Fleming looks 8 / 16 / 24 / 40 ("Seeds"); every
  verdict reads the EMA weights' loss; predictions and arm (d)'s inputs regenerated for dense → hybrid (no pair fires).
- 2026-11-13, before any run: blinded re-estimation of the compared seeds (registered in 96f2f95) replaced by
  O'Brien–Fleming looks, for the "Seeds" table's power on the divergence laws and the double well; the headline, Δ and
  the cross-architecture cost read the first look's 8 seeds, not a gate-selected count.
