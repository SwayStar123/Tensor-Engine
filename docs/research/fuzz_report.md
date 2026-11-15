# Theory fuzzer: where the engine's rules disagree with the executed network (task 69)

The fuzzer lives in `experiments/fuzz/`, one concept per module:

| Module | Concept |
|---|---|
| `graphs` | random recipes over every primitive kind |
| `shrink` | ddmin, for recipes and chains |
| `gate` | the calibrated slope gate |
| `mutants` | planted rule errors |
| `run` | the architecture sweep driver |
| `chains` | random optimizer chains |
| `quadratic` | the frozen-quadratic setting |
| `optimum` | the optimal-lr estimator and comparison |
| `closed_form` | exact heavy-ball references |
| `calibration` | bands and held-out rates |
| `optim` | the optimizer sweep and CLI |

Its TP-limit comparison is the library's `limit_reference` (`tensor_engine.tp.reference`).

It validates and is never an input: nothing here feeds an engine constant or exponent. Engine bugs are listed, not
fixed. The one fix here is to validation code: `validate.measure` / `measure_first_step` redrew dropout masks after
the step (V1).

Generated outputs (sweep records, summaries, power and calibration JSON) are gitignored under `results/fuzz/`. This
report is the only committed result: the minimal cases needed for each finding are written into it.

Reproduce with:
- `python -m experiments.fuzz.run run --seeds 0:40 --optimizers sgd,adam,muon,lion --out DIR`, then `summarize`;
- `python -m experiments.fuzz.optim {fuzz,cases,power,calibrate,held-out}`;
- `python -m experiments.fuzz.mutants`.

## What ran

**Architecture sweep** (`arch2`, current gate): 40 recipe seeds × SGD/Adam/Muon/Lion, along width (33 runs per
optimizer), depth (24) and seq (8).
- **Construction coverage:** all 42 primitive kinds (`KINDS`) and every activation in `ACTIVATIONS` occur in built
  recipes, asserted by set equality.
- **Measured coverage:** kinds occurring in at least one recipe that derived and was measured under that optimizer.
  It is the same for SGD, Adam, Muon and Lion:

  | Axis | Measured | Missing |
  |---|---|---|
  | any | 41/42 | `spatial_transform` |
  | width | 41/42 | `spatial_transform` |
  | depth | 40/42 | `lerp`, `spatial_transform` |
  | seq | 33/42 | `hyper_residual`, `lerp`, `position_reduce`, `score_bias`, `sink_softmax`, `spatial_pool`, `spatial_transform`, `stop_gradient`, `unfold` |
- 33 of 40 recipes derive under all four optimizers. The 7 others are refused loudly (B1).
- Verdicts:

  | | agree | mismatch | unresolved | unobservable |
  |---|---|---|---|---|
  | calibrated axes | 18821 | 2727 | 9724 | 844 |
  | seq (not calibrated) | 2239 | 477 | 780 | 64 |

  The resolved fraction is 0.70; the first sweep at the old gate (`arch/`) had 0.11. The sweep's statistics were
  measured before the master merge, then re-judged at the current band.
- 631 fine mismatch groups merge into 24 findings at the coarse key (quantity, sign, axis). The 143 most frequent fine
  groups were shrunk, stopped by budget; the single-occurrence tail is listed unshrunk.
- Every finding is triaged below or attributed to a stated cause: finite-size bias, A13, A11 or seq. The SGD fires on
  seeds 8, 11 and parts of 1 and 25 stay unattributed.

**TP limit (width only):** run where a limit rule exists. Lion and `score_bias` have none, and attention-heavy recipes
are capped at 120 s per run.

**Optimizer sweep:**
- Random chains drawn from `executed_transforms()` and their nested and composed classes; coverage is asserted by set
  equality.
- About 25% of constructions are refused loudly.
- The shipped `EngineOptimizer` runs on frozen quadratics across B and K.

**Generality.**
- No primitive kind or optimizer is skipped or special-cased by name. The `kind ==` branches in `graphs.py` choose
  between a motif's own variants.
- The construction table (motifs) is fuzzer data, but the registry gates coverage: a new primitive fails
  `test_sweep_covers_every_kind_and_activation` until it is reachable.
- Deriving the motifs from the registry would need a per-primitive fuzz hook, a base-class hook growth CLAUDE.md warns
  against.

## Calibration (item 4)

### Architecture gate (`gate.CALIBRATED`)

**Estimator.**
- Per seed, the least-squares log-log slope over ratios 1, 2, 4, 8, 16 minus the engine's slope, paired within the
  seed (`validate.seed_slopes` over `validate.Executed.x`; the engine's slope, bound side and crossovers from
  `validate._checks`). One model and batch are drawn per seed and ratio.
- A derived bound (`validate.bounds`) is judged on its closed side only; a quantity measured across a crossover of its
  exponent is unobservable. The graph is derived at the measurement's counts (`validate.at_measurement`).
- The seed mean is judged with a Student-t interval.
- Finite-size bias is handled by the 16× span rather than by a bias model.
- The estimator was chosen among alternatives (size-weighted, tail, Richardson, fitted 1/n terms) in an unshipped
  scratch comparison. No claim is made about which data that choice saw.

**Adaptive seeds.**
- Looks at 8, 16 and 24 seeds. A run stops at the first look with no unresolved quantity.
- Bonferroni runs over the run's quantities × all three looks, so the level holds under any stopping rule.
- `gate.excess` is the exact least non-firing band of that sequential procedure (tested).

**Common random numbers across widths are only partial.**
- Seeds are shared per ratio, but the data streams diverge with tensor sizes.
- Fully shared data cut the per-seed slope SD by about 8% (3 runs). It needs a `validate.measure` change; the diff is
  recorded in todo and not adopted here.

**Band 0.23: what it is calibrated on.**
- **Set:** `calibrate()` over all 29 runs of `split()[0]`. This is the predefined split rule's calibration half of the
  primitives' conformance cases, with documented `validate.Deviation`s removed and no run excluded:
  - 11 kinds: pool, depth_stack, feature_softmax, grouped, depth_read, feature_reduce, mix, shortconv, sinkhorn,
    spatial_transform, unfold;
  - the rule sorts kinds by (axes, name) and alternates them.
- **Seeds:** 0–23. **Statistic:** the sequential `excess`.
- **Quantile:** the 28th of 29 excesses, i.e. the largest after dropping the single largest run: 0.221
  (depth_stack/depth/muon: depth-axis grad / param rows at X +0.2 to +0.3), rounded up to 0.23. With 29 runs this is
  not a principled 5% level. The slow test re-selects it exactly at head.
- **The run above it:** grouped/width/HyperP at 0.361, finding A1.

**History of the band.**
- 0.12 dropped the A1 run because the gate fired on it, which is circular.
- 0.15 was the same quantile with A1 kept, at the old Richardson statistic, 12 seeds and ratios to 8.
- 0.19 came from the current estimator on the 25-run half.
- The master merge's engine changes moved the quantile run from 0.184 to just above 0.19, giving 0.20.
- The new dropout conformance case then shifted the alternating split (six kinds swapped halves). Re-selection on the
  new 29-run half gives 0.20 again.
- Train 11 (#113's gate and train 10 merged; the fuzzer ported to them) moved the quantile run to
  depth_stack/depth/muon at 0.221 (from 0.104), giving 0.23. Cause: #113 narrowed the AttnRes case's documented
  deviations to the profile rows beyond its 0.3 allowance, so the rows inside it (X +0.2 to +0.3) enter the null; a
  swap of the deviation lists alone reproduces both values, and every measurement change moves the run by 0
  (findings 2026-11-06).

**Error rates.**
- These are on conformance cases. The random-graph rate, 20/41 runs firing, is in the next subsection.
- The held-out half is not untouched:
  - it was evaluated at bands 0.19 and 0.20, and its fire was triaged (A7);
  - six of its current kinds (keymask, score_bias, sink_softmax, spatial_pool, stop_gradient, zero) were in the
    calibration half before the split moved, measured there at seeds 0–23; the held-out evaluation uses seeds 24+.
- Runs within a kind are correlated, so the kind-level rate is the honest one.

| Measure | Result |
|---|---|
| Calibration half | 1/29 runs fire (A1) |
| Held-out half, kinds, current split, band 0.23 (train 11) | 0/11, CP [0, 0.285] |
| Held-out half, runs, current split, band 0.23 (train 11) | 0/20, CP [0, 0.168] |
| Held-out resolved fraction, band 0.23 (train 11) | 0.970 (1270 agree, 39 unresolved, 28 unobservable) |
| Held-out half, kinds (correlated runs merged), current split, band 0.20 | 0/11, CP [0, 0.285] |
| Held-out half, runs, current split, band 0.20 | 0/20, CP [0, 0.168] |
| Held-out half, runs, previous split, band 0.20 | 0/22, CP [0, 0.154] |
| Held-out half, runs, previous split, band 0.19 | 1/22, CP [0.001, 0.228] (route/experts/muon `delta gate`, X −0.21 ± 0.02: A7) |
| Held-out resolved fraction, current split | 0.953 (1085 agree, 54 unresolved, 28 unobservable) |

**Power.**
- **Scope:** width only; three zoo graphs (an mlp, a GLU transformer, a deep transformer); SGD, Adam and Muon (no Lion).
  The two transformers are measured at `gradient_scale="init"`.
- **Definitions:** recovered is a fire at the mutant's footprint. At-op is a fire on the mutated op's own output,
  parameter or (for backward) inputs.

| Planted offset | Recovered / observable | At-op / observable |
|---|---|---|
| ±1/2 | 168/171 [0.950, 0.996] | 162/171 [0.902, 0.976] |
| ±1/4 | 153/171 [0.839, 0.936] | 149/171 [0.812, 0.918] |

- Per config at ±1/4:

  | Config | Recovered | At-op |
  |---|---|---|
  | mlp | 54/54 | 51/54 |
  | transformer_glu | 90/105 | 89/105 |
  | deep_transformer | 9/12 | 9/12 |

- At-op can include a fire that also occurs without the mutant, so it is not a strict localisation rate.

- At both offsets 21 mutants are refused by the engine and 6 are absorbed exactly.
- Of the misses (3 at ±1/2, 18 at ±1/4), 3 and 15 fired elsewhere but not at the footprint. They are mostly
  transformer_glu attention delta and backward mutants (14 of the 21), plus 3 in deep_transformer.
- At band 0.19, before the master merge, power was 171/171 and 168/171.
- The previous gate had 158/171 at ±1/2 and 105/171 at ±1/4.
- Detection limit: ¼.

### Random-graph false-alarm rate: not at the stated level; the gate is not calibrated on random graphs

**Null:** width rows of fuzz graphs where the TP limit independently agrees with the engine.

**Rate (40 seeds, band 0.20):**

| Unit | Fired / total | CP |
|---|---|---|
| Runs | 20/41 | [0.33, 0.65] |
| Rows | 105/3423 | [0.025, 0.037] |

Excluding only the structure A13 selects (a derived criterion: SGD parameters with `grad_init < grad_peak`, and the
tensors their updates attain) leaves **16/41** runs (CP [0.24, 0.55]) and 86/3282 rows. That is an upper bound on what
A13 explains: the narrower "shifted" reading leaves 20/41.

The remaining fires have three causes:
- **Finite-size bias** at the fuzz's base widths (2–16, batch 2, against 32–64 in the calibration set). This covers most
  Adam (9/16 runs) and Muon (6/16) fires:
  - at 33 seeds, 48 of 54 fired rows decayed toward the engine across the ratios;
  - re-measured at ratios 4–64, the fires fell from 27 to 17 (seed 11 Adam 4 → 0, seed 22 Muon 8 → 3).
- **A13**, on SGD only. A fixed batch leaves its fires unchanged; the engine's own `gradient_scale="init"` removes them.
- **Not attributed:** SGD fires on seeds 8, 11 and parts of 1 and 25 persist under `gradient_scale="init"`. They are not
  A13 and are unclassified.

TP's step-0 rows on the A13 graphs read the init gradient as r^-1/2, so on those graphs TP's step-1 "agree" is not a
clean null.

**Missing piece** (todo): the rate at base widths matched to the calibration set, with the A13 structure out of the
null.

### Seq axis: not calibrated

- No conformance case declares a sequence axis, so there is no predefined calibration set.
- A probe on four seq graphs (24 seeds, ratios 1–16) shows systematic deviations, not noise:
  - param / delta rows at about −½;
  - grad rows at about +¼.
- This is the incoherent position sums of random-target data at init, against the engine's coherent-sum (training)
  reading.
- A band fitted to it would absorb a systematic ½. Seq verdicts therefore carry `[uncalibrated axis]`.
- **Missing piece** (todo): seq-axis conformance cases whose data makes position sums coherent.

### Optimizer gate

- **Band:** 0.060 at K0 = 32 and 0.0098 at K0 = 128. It is the largest exact (closed-form heavy-ball) residual on the
  calibration quadratics: finite-size plus grid bias.
- **SD inflation:** 1.55, selected on calibration data.
- **Held-out:** FPR 0/96 comparisons, CP [0, 0.038]; CI coverage 191/192.
- **Sweeps:** Holm at 0.05.
- **Scope of the null:** the band and the SD inflation come from heavy-ball SGD's closed form (slow class; inflation
  selected on K0 = 32 / 128 comparisons, 16 seeds; held-out FPR there). Named cases take heavy ball's band in their own
  memory class (`case_null`; fixed β = 0.5: 0.0066 at K0 = 128, with the slow class's inflation and no held-out FPR of
  its own); hybrid memory has none and is unjudged. Heavy ball's band does not cover a nonlinear readout's finite-memory
  saturation (findings 2026-11-06). The fuzz sweeps' Adam / Lion / Muon verdicts stay uncalibrated.
- **Power:**

  | Optimizer | 0.05 | 0.1 | 0.2 | 0.5 |
  |---|---|---|---|---|
  | SGD | 4/8 | 6–7/8 | 8/8 | 8/8 |
  | Adam | 0/8 | 3/8 | 8/8 | 8/8 |

## Findings, ranked by real-world use affected

Class: **bug** = engine bug (follow-up PR); **pre** = missing precondition (the rule should refuse or state);
**gap** = theory gap (math question below); **art** = fuzzer, validator or data artefact.

### Engine coefficients and derivations

| # | Class | Finding | Minimal case | Root cause | Affects |
|---|---|---|---|---|---|
| A1 | pre | HyperP's hidden per-step changes grow like width^+0.5 (W_o pair slopes +0.23 → +0.51; Adam / Muon on the same graph ±0.06). The grouped conformance case passes only at its 0.25 tolerance. | `conformance_cases()['grouped']` under HYPERP, ratios (4, 8, 16) | A normalised sphere step of a flat transform has spectral norm ∝ R/√r. `Orthogonal(rank="full")` does not state `FULL_RANK_GRADIENT` (calculus.py:1343), and `Manifold.lr` (calculus.py:2280) reads the full rank. Here the rank is capped by vocab 64. `rank="one"/"auto"` conforms (+0.03). | HyperP / MOONLIGHT / DEEPSEEK_V41 on byte- or char-level vocabularies, few-class heads, small-batch fine-tunes |
| A2 | bug | Learned position table: parameter gradient ∝ seq^-1 (measured −1.02 under every optimizer), engine seq^0. | `input(pos, position_index)` → `linear(zero_init)` → add to the embedding → stream → tied unembed | A row read once per sequence gets one position's gradient under the mean loss. The rules read one use's gradient (rules.py:456-467, linear.py:92). The row-share law feeds only the coherence sum (linear.py:508-517). | GPT-2-style learned absolute positions along seq: the SGD lr is missing a factor of seq, Adam ε is off by T, and Muon's per-column change falls like T^-1/2 beyond ctx > d |
| A3 | bug | The slow / hybrid memory lr is returned for a `TrainingScale` with no iso-horizon family. With fixed mean force A the exact optimum is η* ∝ AΔ/(KA² + σ²/B): K^0 along K, B^1 at K = 1. The engine gives K^-1/2 and B^1/2 (SGD) or B^0 (Adam). | `schedule(Identity(), TrainingScale(Mono(), ...))`; optim case "p11 one step" | Only the fixed-memory branch checks `_has_joint_scaling` (sde.py:593, 617); the slow branch (sde.py:621-630) does not. `ISO_HORIZON` does not state that it needs a family. | Any user `TrainingScale` other than `weak_force` (silent) |
| A4 | bug | 0 positivity classifications (B1) refuse real models. | `linear(width)` → hardswish → norm → linear → loss | `positivity.ATTAINS` / recurrence `ATTAINS_ENTRIES` are keyed by positional role strings and are incomplete. The guard test (test_claims_positivity.py:547) covers only its fixture. | See B1 |
| A5 | pre | The lr exponent depends on the displacement scale Δ, which `TrainingScale` has no field for. On the "offset" quadratic (Δ ∝ D^-1/2) the exact answer is −2.0 along K, the engine's −3/2; same `TrainingScale` as the "force" quadratic, where the engine is right. | optim `exact_residuals` offset quadratic | sde.py:628 assumes Δ = Θ(1), unstated in `ISO_HORIZON` / `weak_force` | Every batch / duration rule; Δ is unknown for real losses |
| A6 | bug | A scalar gain feeding a norm has an identically zero gradient, but the engine assigns it an lr and weight decay. Decay then shrinks g geometrically until the norm's ε takes over. | `norm(gain(x, dims=()))` | The norm declares scale invariance (norm.py:153-155), but nothing applies it to a gain with no dims. | Any scalar gain before a norm (some adaLN / layer-scale variants) |
| A7 | pre | Experts axis at a fixed number of tokens per step: `delta gate` / `W_gate` / `W_up` decay (X −0.23). Members start getting no positions: empty fraction 20% at N = 32, P = 32, k = 2. | `conformance_cases()['route']`, Adam, experts | `BALANCED_EXPOSURE` (route.py) conditions on a member being selected. P·k/N ≳ 1 is not stated. | Fixed-batch experts-axis tests only; real MoE steps are not affected |
| A8 | pre | `Clipped(Identity())` keeps SGD's exponents where the clip binds: residual −0.75 along B, persistent. | optim `fuzz` chain `sgd_clipped` | `UPDATE_CLIPPING` (update_norms.py:191) admits it is exact only unbound. There is no base RMS / d input to tell when the clip binds. | Clips on non-normalised inners |
| A9 | pre | The `mean_noise_ratio` reading is undocumented: it is compared with σD^-1/2 at axis = 1 in absolute units. A base-relative reading gives −3/2 where the engine gives −2. Near the crossover neither holds (−1.86). The log relaxation factor is stated only under `regime_change`. | optim "input reading" case | sde.py:237-257 | Users of a custom `TrainingScale` |
| A10 | gap (resolved) | Fixed-memory Lion and exact-polar Muon now derive (B/D)^1/2 (task 79). On heavy ball's fixed-class null, K0 = 128, 64 seeds: Lion B^+0.514, K^-0.509; exact polar B^+0.520, K^-0.482; consistent to ±0.04 (B cancels, so the B columns repeat the K path, not a second check). The earlier K^-0.56..-0.57 (16 seeds) was within noise. Quintic Muon derives under its stated susceptibility premise (2026-11-15, findings). | optim `cases --case fixed-beta --seeds 64` | Lion / polar: p16's limit under stated certificates; quintic: not monotone | Batch / duration transfer for default (fixed-memory) Muon. **Q1.** |
| A11 | gap | AttnRes: with a zero-init query the read's change grows with depth: `ln` +0.8…+1.3, W +0.77…+1.24 (48 seeds, all four 12-seed blocks agree). Matches the open AttnRes deviation (findings 2026-10-11). | depth_stack + zero-init depth_read + concat (seed 9) | The read starts as a mean of uncorrelated sources, scale L^-1/2. The engine reads its trained scale as Θ(1). | Attention-residual / depth-read stacks. **Q2.** |
| A12 | bug | Dead branch ending in a norm: KeyError in `solve._unattained_divisors`. | an unread `norm(linear(x))` next to `loss(linear(x))` | `ctx.divided` is collected over dead ops, and solve.py:558 reads `d.params[owner]` | Unused heads with a norm (MTP, pooler, projection + l2) on the library path |
| A13 | pre | Under a gradient-linear step (SGD; not Adam, Muon or Lion), the lr is sized from the training-scale gradient (`grad_peak`). For a parameter whose gradient is a width contraction of factors that are independent at init (CLT at init, LLN once training aligns them), the engine's own `grad_init` is n^-1/2 lower. Until training correlates the sum, that parameter's update sits n^-1/2 below the maximal update: W_gate / gate X −0.62 ± 0.26 (d = 32), −0.54 ± 0.14 (d = 64); −0.1 under `gradient_scale="init"`; Adam agrees; a plain MLP agrees everywhere. Scope is derived: exactly the parameters with `grad_init < grad_peak` under a gradient-linear step. Not early SGD in general. | `tokens → W_gate(vocab → n) → sigmoid → mix(·, v) → W_out → loss`, with v a dense input of dims (n, m~width). Embedding and value projection are not needed; sigmoid and W_out are (without them other deviations appear, candidates C1 / C2). | The training reading is global (`Assumptions.gradient_scale`, assumptions.py:735) and enters through `gradient_coherence` (rulelang/vocabulary.py:93-95; mix.py:119-122), `grad_peak` (solve.py:254-266, 1776-1787) and SGD's lr (calculus.py:2145-2150). W_gate's `assumes` lists "coefficient-gradient independence" (assumptions.py:274) and "sgd sized by its largest gradient" (calculus.py:654, the opposite direction only). No affected rule states that its lr rests on the training reading. | SGD on gated mixes / coefficient weights (mix, hyper_residual) before training aligns them |

B1. Refusal families:
- **`act_bounded_forward`:** hardswish, relu6.
- **`passthrough`:** hardsigmoid, which has no attainment key for `act_hardsigmoid_forward`.
- **`delta_rule_unroll`:**
  - β absent: roles are positional and shift;
  - q is k (aliasing);
  - a linear-output decay.
- **shortconv `zero_init`:** a `grown+x0` row is missing.

All trigger only with a divisor (norm) downstream. One root cause (A4). This blocks MobileNetV2/V3, EfficientNet-lite,
hardsigmoid SE gates, DeltaNet with β = 1 plus an output norm, shared-QK linear attention, and zero-init shortconv. The
hardswish / relu6 lower bound is a small missing claim.

Candidates found while shrinking A13 (triaged at d = 32, batch 4 x 16, ratios 1-8, 16-24 seeds):
- **C1** (no sigmoid): rows equal A13's within CI. SGD `delta` W_gate / mix (−0.58 / −0.65) are A13 (−0.09 / −0.15
  under `gradient_scale="init"`). `delta W_out` is finite size: under Adam −0.265 ± 0.007 vs the engine's
  `sign_update_coherence` crossover (3.14x base) at −0.262 (base 128: −0.110 vs −0.116); under SGD −0.31, falling to
  −0.14 at base 128, no crossover recorded. The report's −1.36 / −0.86 came from base widths 2–16.
- **C2** (loss on the mix): stated. Cross-entropy over m ~ width classes has gradient p − onehot: grad mix −0.526 ±
  0.004 (engine 0), W_gate grad −0.01 (engine +1), SGD `delta` −0.99. `Graph.loss` seeds Θ(1) per coordinate (solve.py
  `_backward_sweep`); every rule upstream of a loss over a scaled dim states `UNIT_LOSS_GRADIENT`. Not reachable with
  one exponent per tensor (`docs/research/theory_fuzzer.md`).

### Validation and diagnostics (no shipped coefficient changes)

| # | Class | Finding | Root cause |
|---|---|---|---|
| V1 | bug, **fixed here** | The depth-axis `delta` group, about 160 rows (engine 0, measured ≈ −0.6 under α = 1 / nGPT), was dropout noise. Minimal repro: `input → linear(width) → dropout → linear → loss`, `validate.measure(..., base_lr=0.0, ratios=(1, 2, 4))`. Before the fix `delta` at the dropout ops is 0.36 with lr = 0; after it, every `delta` is exactly 0 (`tests/test_validate_dropout.py`). In arch2 the dropout seeds' depth groups vanished (seed 22: none left; seed 21: 1 row). | `validate.measure` and `measure_first_step` redrew the masks for the after-step forward. They now restore the pre-forward RNG state. `dropout` has no conformance case, so nothing caught it. |
| V2 | art (validator convention) | keymask → softmax along seq: forward −0.51 vs engine 0. Over the visible keys it is −0.02. | `validate._rms` averages over masked exact zeros (validate.py:319). |
| V3 | bug (TP calculator) | TP `feature_reduce` gives 0 for the mean (engine −½, measured −0.41…−0.51) and −1 for the sum (measured −0.48). | feature_reduce.py:193-194 maps through the sample coordinates without the count factor or the zero-mean fluctuation. |
| V4 | open (onset over-predicts, safe direction) | On a 1-layer transformer, TP is smaller at step 1 only for `delta scores0/probs0` (n^-1/2 vs onset's r^0); it agrees from step 2. In a 2-layer one, layer 1's `scores1/probs1` are r^0 at step 1 in TP (also at 128 / 512 particles). | Layer 0: the Θ(1) Δq is W_q0·Δa (CLT against k); only the part built through the scores' backward carries k, n^-1/2 at step 1. Reading only that part aligned under-predicts layer 1 (onset −½, TP 0); no derived condition tells the layers apart (findings log 2026-11-06). `test_step_one_changes_are_never_below_the_limit` pins onset ≥ TP. |
| V5 | art (comparison) | 188 Muon `update` rows: TP is smaller by r^-1/2. | The fixed-batch limit has low-rank updates, but `tp_check` derives Muon at rank "full". `tp/compare.py:224` does not check that the rank assumptions match. |
| V6 | bug (minor) | `check_forward_homogeneity` raises a bare RuntimeError. Some mutated derivations take more than 15 min (`desiderata.split` recursion) with no timeout. A `linalg.eigh` crash appears in Kronecker hybrid at diverging lr. | — |
| V7 | art (gate) | Readout `delta` at step 3 along width (documented "head approaches its limit from below"), and one noisy non-monotone attend group (seed 7). | The bias is not 1/size. The fuzzer flags it; the test lists already document it. |
| V8 | pre (data law) | Attention output along seq (seed 39): `value_independence` is violated by 16 one-hot tokens over 64 positions. | Already stated in `Assumptions`; the fuzzer's data violates it. |

### Pro-answer claims (unverified; `tests/references.py` `PRO_ANSWER_CLAIMS`)

| Claim | Engine | Measured | Verdict |
|---|---|---|---|
| p9: sign after a slow EMA needs lr ∝ K^-1 (Thm 14: tightness at zero force) | −1 | −1.002 [−1.081, −0.923]: the loss-optimal lr of the undamped sign step (Lion's) with slow memory, β1 = β2, on a frozen quadratic with force; a related check, not the theorem's statement | engine and claim agree. With unequal betas (0.9, 0.99) the residual is still −0.13 at K0 = 1024. |
| p11 Thm 5.1: one step, η* ∝ B^((d+1)/2), d the gradient homogeneity | ½ (SGD), 0 (Adam), Undetermined (Lion, Muon) | 1.008, 0.507, 0.507, 0.518 | the claim holds; the engine is wrong at fixed A (A3) |
| fixed-β classes | Adam (B/D)^½ | 0.50 / −0.53 | consistent. Lion and exact-polar Muon now derive it and are consistent on the fixed-class null (A10). |

## Math questions (theory gaps)

**Q1: fixed-filter sign and polar steps.**
- Let x_{k+1} = x_k − η T(c_k), where:
  - c_k = Σ_j w_j g_{k−j} is a fixed geometric filter, independent of B and D;
  - g_k = H(x_k − x*) + ξ_k/√B, with ξ_k iid N(0, σ²I);
  - T is odd and 0-homogeneous: entrywise sign, or polar(·) = UVᵀ on n×m matrices.
- Weak-force family indexed by D = BK: σ fixed, H = H₀D^-1/2, x₀ − x* fixed.
- Prove (i)–(iii):
  - (i) With η = c√(B/D) and K → ∞, t ↦ x_{⌊tK⌋} converges to an SDE. Its drift is −cJA/σ_c, where J is T's
    Gaussian linear susceptibility at the filter's stationary covariance. Its diffusion is c²Γ/K, where
    Γ = Σ_ℓ Cov(T(c₀), T(c_ℓ));
    for sign, (2/π) arcsin ρ_ℓ.
  - (ii) Hence η* ∝ (B/D)^½, with explicit bounds in A√B/σ and 1/K.
  - (iii) For polar on Gaussian matrices, J and Γ are finite and nonzero; check the integrability of the 1/(σ_i + σ_j)
    factors.
- Or give a counterexample: a heavy-tailed filter, or min(n, m) = 1.
- Measured: Lion B^+0.48±0.08, K^−0.57±0.10; Muon (μ = 0.5) B^+0.51±0.12, K^−0.56±0.10. Engine: Undetermined.

**Q2: depth read with a zero-init query.**
- Setting:
  - Sources v₀ = e and v_s = W2_s φ(W1_s u_s), s = 1…L.
  - Block l reads h_l = Σ_{s≤l} α_{l,s} v_s, with α = softmax_s(q_l · RMSNorm(v_s)) and q_l = 0 at init (α = 1/(l+1)).
  - u_l = RMSNorm(h_l). Train with Adam, block lr η·L^a.
- Measured (n = 8, L = 2…32, 24 seeds, step 1, a = 0): RMS h ~ L^-0.45, Δu ~ L^+0.8…1.0, Δv ~ L^+0.6. SGD is
  steeper (+1.3).
- Engine: every delta 0. It reads h's trained scale as Θ(1).
- Asked:
  - (i) the step-O(1) exponent of E‖Δu_l‖² in L per optimizer at a = 0;
  - (ii) whether the sources' trained parts correlate enough for h to reach Θ(1), or h keeps its (l+1)^-1/2 scale,
    which would make a = −½ the right block lr for sign-like steps;
  - (iii) the resulting maximal lr / ε exponents for the blocks and q.

Already closed-form (follow-ups, not questions):
- A2: per-row gradient (1/(BT)) Σ_b g_{b,t}. The Muon column RMS of polar(G) is √(min(d, BT, T)/T) · d^-1/2.
- A3 / A5: the SGD closed form above.
- A1: the spectral norm of a rank-r normalised step.

## Follow-up PRs (not here)

1. **A4 / B1 attainment coverage.** Coverage over the builders' configuration space; slot-named roles; alias
   canonicalisation; the missing rows; a hardswish / relu6 lower-bound claim.
2. **A2.** Row-share law in the parameter-gradient scale.
3. **A3 + A5 + A9 (sde).** Refuse a `TrainingScale` with no iso-horizon family on every memory class; a displacement
   exponent (or state Δ = Θ(1)); document `mean_noise_ratio`.
4. **A1.** State `FULL_RANK_GRADIENT` (or refuse) for normalised manifold steps of flat transforms; use a declared rank
   in HyperP-family presets.
5. **A6.** Apply scale invariance to dimensionless gains before a norm (zero gradient, so no lr / wd).
6. **A12.** Restrict divisors to the loss's ancestors.
7. **A13.** Put the training-gradient reading in the affected rules' `assumes`.
8. **A7, A8.** State P·k/N ≳ 1 on the experts axis; take a base RMS / d input and refuse where the clip binds.
9. **V2 (validate).** RMS over visible keys. V1 is fixed here, with a dropout conformance case.
10. **V3, V4, V5 (tp / onset).** The feature_reduce limit; onset's grown vs propagated change; the rank-assumption
    check in compare.

## Arch2 findings not listed above

- **('delta', +, depth) ×947, ('grad', +, depth) ×224, ('param', +, depth) ×164:** seeds 3, 4, 8, 9, 10, 12, 20, 26,
  27, 34. Every minimal recipe is a depth_stack with a zero-init depth_read, which is A11 (Q2).
- **('delta', −, width) ×1245:** 26 seeds, all four optimizers.
  - For Adam, Muon and Lion it is finite-size bias at the fuzz's base widths (see the random-graph rate above).
  - For SGD, partly A13 (the derived structure above) and partly unattributed.
  - The readout cases are the documented "head approaches its limit from below" (V7).
- **seq groups:** the uncalibrated seq systematic (incoherent position sums at init), plus A2 and V2 inside them.
- **('delta', −, depth) ×76:** seeds 0, 6, 11, 14, 21, 35, X −0.35…−0.5, with and without dropout.
  - This is the stream's update-driven decay under α = 1, which `test_transformer_depth` already lists as an expected
    deviation.
  - It is unexplained in theory; it joins Q2's depth question in todo.

## Rerun after task 77 (2026-11-07)

At the PR head (7130d0529): `check` on seeds 0–39 under SGD / Adam / Muon / Lion, `optim cases`, and the arch sweep at
shrink budget 0 on 19 seeds (0–4, 6, 8, 9, 11, 14, 15, 19, 23, 25, 26, 30, 31, 36, 37; chosen for A2 / A13 / seq content).

| Finding | master | task 77 |
|---|---|---|
| A2 | position-table grad seq^0 (measured −1.02) | seq^-1 at both gradient scales; no seq row near −1 in the sweep |
| A3, p11, K^0 | slow / hybrid lr returned (SGD ½, Adam 0) | Undetermined, `NO_ISO_HORIZON_FAMILY` |
| A4 / B1 | seeds 2, 13, 16, 17, 31, 32, 33 refused under Adam | all 40 seeds derive under all four optimizers (160 / 160) |
| A5 | offset quadratic −3/2 vs −2 | derived (`TrainingScale.displacement`): −2, residual +0.002 vs the exact optimum |
| A6 | gain before a norm gets lr 1, wd 1 | unstepped (`LOSS_INVARIANT_PARAMETER`, the norm's eps dominance) |
| A8 | `sgd_clipped` mismatch | Undetermined where the clip may bind (also under wrappers) |
| A9 | input reading mismatch | Undetermined (off the family); the absolute reading is the only correct one |
| A12 | KeyError | derives; dead parameters unstepped |
| M9 | slow `Dual(sign)` derived | refused |
| A1, A7, A13, C2 | silent | read or stated (`RANK_READING` / `FULL_RANK_GRADIENT`, `ROUTED_SELECTION`, `TRAINING_GRADIENT_LR`, `UNIT_LOSS_GRADIENT`) |
| A10 | fixed-memory Lion / Muon Undetermined | Lion and exact-polar Muon derive (B/D)^½ (task 79); quintic Muon under a stated, checked premise (2026-11-15) |
| A11 | open | open (depth-read seeds 4, 8, 9 fire `delta` + depth) |

Sweep verdicts (every recipe derived): agree 13799, mismatch 1180, unresolved 3041, unobservable 512. The groups left
are known: SGD `delta` − width (A13 and finite size at base widths 2–16), zero-init depth reads (A11), the uncalibrated
seq systematic (param ≈ −½), the α = 1 stream decay along depth (seeds 0, 6, 11), and seed 11's `forward` − width
(X −0.32, identical on master). Nothing new; no crash.

## Limits of this run

- **Power:** ±¼ deviations are detected at 0.89 (attention backward / delta rules weakest); smaller ones are
  not. 0.30 of the sweep's quantities stay unresolved.
- **Random graphs and seq:** not calibrated (above).
- **Shrinks:** 143 of about 660 shrinks ran; the tail is unshrunk.
- **TP:** width only, and too expensive on attention beyond 1–3 steps.
