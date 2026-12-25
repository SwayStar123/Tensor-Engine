# Width-transfer demos: each architecture's base lr tuned at its own proxy, zero-shot along width

Pre-registered: written before any GPU run. The "Predictions" block and `predictions.json` are generated from the
engine's derivations (`python -m experiments.demos.predictions --write`) and committed before the first run; the
registered commit is the one the runs record. Every GPU launch's rank 0 refuses to start any training unless
`predictions.json` is committed unmodified and equals a regeneration from the committed code at the training sequence
(`predictions.registered`), and logs its SHA-256 (`vast.run`, ROOT/launches.jsonl). Changes after a phase starts go to
the change log with their reason; a phase's verdicts are never edited after it ran. Single source of the plan's numbers:
`experiments/demos/plan.py`.

## Questions

Per architecture, on its own engine rules:

1. **Width transfer (the headline).** The base lr is tuned at the architecture's own proxy width (d256). Used zero-shot
   at every width up to d2048, is it as good as SP and μP tuned on that architecture at that width?
2. **Width exponents, by step conformance.** Does each stepped read's own-output change follow the Engine's derived
   width exponent over 256 → 2048, within ±τ, on a test that sees a planted ⅛ error ("Statistics", phase S)? The
   base-lr optimum's drift is reported, not gated: the argmin cannot see such an error (change log 2026-12-25).

No base constant crosses architectures (owner, 2026-11-27 / 2026-12-01).

## Architectures and readiness

An architecture enters the plan (`plan.VARIANTS`, the frozen predictions) only past its **readiness gate**: its
release-tier width conformance has no unlisted misses, and its width targets are not refused. Entering is a dated
change-log entry before its first GPU run. Dense runs first.

| architecture | model | gate (2026-12-09) |
|---|---|---|
| dense Llama | `experiments/models/llama.py` (below) | ready |
| DeepSeek-V4.1-Flash, reduced | the `deepseek_v41` replica (`docs/papers/deepseek_v41_flash.md`) | not ready: width targets apply given their premises; the replica gate (`tests/test_conformance_coverage_replica.py`) fails on 8 listed width misses (`tests/known_misses.py`, `replica_group("deepseek_v41")`) and lost coverage |
| Kimi K3, reduced | `experiments/models/kimi.py` | not ready: width targets apply; the replica gate lists no miss but loses coverage on 53 of 60 parameter tests (a depth read's pseudo-query has no derived P_eff) |

## Model

Dense: `experiments/models/llama.py`: pre-RMSNorm, untied embeddings, no biases, head dim 64, depth 4, vocabulary
50304, sequence 1024, the SwiGLU FFN (hidden 11d/4), bf16 autocast with fp32 master weights and optimizer states, every
layer attention: GQA (kv heads = heads / 4), RoPE, QK-norm a parameter-free per-head RMSNorm (the release Llama's).
Depth is fixed and not traced: the engine scales along width only, and depth's constants are absorbed by the tuned
base lr, which every width receives at the same depth. DeepSeek's and K3's configs (depth 4, the same widths, data and
tokens) are registered with their gate.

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
0.1, 2% warmup then cosine to 10%. Only the base lr is tuned: the Engine's at each architecture's proxy only (seed 1's
best, `plan.optimum`), SP's and μP's per condition (architecture and width). Everything else (β, ε, weight
decay, warmup, schedule, batch, tokens, init constants) is a fixed protocol constant. An engine run refuses to start
on any unresolved issue or undetermined rule.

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
| S | step conformance (`step_gate.py`, no training run): one update on a 16-token probe of the val split at every width, `step_gate.SEEDS` = 8 model seeds (80 where a tested read's slope sd exceeds 0.07), as derived and with one hidden-to-hidden matrix's lr exponent moved by ±⅛ and ±¼; reported beside it, the same reads across updates 1, 8, 16 and 32 of the Engine's W configuration at its proxy optimum, seeds 2–9 |
| W2 | every width whose optimum is bracketed: the cell's compared seeds (`plan.compared`) on seed 1's finite block (`sweep.finite_block`), look by look until the cell stops ("Seeds"); the Engine also at its own proxy optimum at every width (the headline's zero-shot point) |

## Seeds

The looks govern SP's "falls" only: the Engine's and μP's drift is undetermined and stops at the first look without
the test, and the Engine's width claim is phase S's ("Statistics"), whose seeds are its own. Gate 2.1's test and τ are
unchanged; its level is spent over looks. The calibration laws assume a noise-to-curvature
ratio r = σ/(κh²) (0.3 on the cubic family: sd 0.3, κh² = 1, before the per-seed tilt); at that noise the fixed 40 seeds
reach 0.87–0.97 power (generated block; `python -m experiments.demos.power` prints the seeds each law needs). `python -m
experiments.demos.seed_design generate` simulates the Engine's TOST through the shipped path (`power.fixed`,
`power.sequential`: `plan`'s runs and extensions, `plan.width_gate`, `plan.look`), each law's noise sd and tilt scaled
by f (f = 1: the registered laws); the +τ and −τ draws are independent. The size is the pass rate among the ±τ draws
whose estimand on the blocks the runs choose is in the null (|θ| ≥ τ); on the double well some ±τ draws' estimand lies
inside ±τ, so its unconditional pass rate is higher. SP's one-sided null under the looks is not simulated.
`seed_designs.json` holds the results, the code key (a hash of every project file the generation loaded or read, in the
parent and the pool workers: `provenance.py`) with the git revision they were generated at, and the numpy / scipy / mpmath
versions and BLAS backends of the machine that generated them. `test_seed_designs_block_is_current` checks the block and
the code key, so a change to anything the simulation loads makes them stale; the environment is not checked. The test is
slow-tier. Two commands refresh the block: `rekey` re-stamps the key only if the generator gives bitwise the same
results at the generating revision and at the current code; otherwise (and for new numbers) `generate` regenerates them,
and refuses an environment other than the recorded one. Both run on a snapshot of a clean checkout, so no file they read
can change mid-run. `rekey` proves output-neutrality on the machine it runs on; carrying that to the recorded
environment's numbers assumes the change is platform-neutral, and any doubt means regenerating in that environment.

<!-- seed designs: generated by `python -m experiments.demos.seed_design generate`; do not edit -->

Numbers generated on numpy version 2.5.1, blas scipy-openblas 0.3.33.112.0; OpenBLAS 0.3.33.112.0  USE64BITINT DYNAMIC_ARCH NO_AFFINITY Haswell MAX_THREADS=24, lapack scipy-openblas 0.3.33.112.0; OpenBLAS 0.3.33.112.0  USE64BITINT DYNAMIC_ARCH NO_AFFINITY Haswell MAX_THREADS=24; scipy version 1.18.1, blas scipy-openblas 0.3.31.dev; OpenBLAS 0.3.31.dev DYNAMIC_ARCH NO_AFFINITY Haswell MAX_THREADS=24, lapack scipy-openblas 0.3.31.dev; OpenBLAS 0.3.31.dev DYNAMIC_ARCH NO_AFFINITY Haswell MAX_THREADS=24; mpmath version 1.3.0, backend python from revision 01081ac04d6f719a407e25fb5d9a83fcce6bb243.

300 draws per law and drift, seed 7. Per law: power at drift 0 / mean compared seeds there, at f = 0.5 and f = 1; at drift ±τ (f = 1), the size among draws whose estimand is in the null [its 95% upper bound] (unconditional pass rate; draws decided without the test, left out of the size) / mean seeds.

| design | cubic | edge | quartic | mnar | diverge |
|---|---|---|---|---|---|
| fixed | 1.00 / 40.0 ; 0.96 / 40.0 ; 0.000 [0.005] (0.000; 0) / 40.0 | 1.00 / 40.0 ; 0.98 / 40.0 ; 0.002 [0.008] (0.002; 0) / 40.0 | 1.00 / 40.0 ; 0.89 / 40.0 ; 0.000 [0.006] (0.128; 0) / 40.0 | 1.00 / 40.0 ; 0.96 / 40.0 ; 0.000 [0.005] (0.000; 0) / 40.0 | 0.93 / 40.0 ; 0.89 / 40.0 ; 0.000 [0.005] (0.000; 0) / 40.0 |
| registered | 1.00 / 16.3 ; 0.91 / 35.5 ; 0.000 [0.005] (0.000; 0) / 40.0 | 1.00 / 16.3 ; 0.96 / 35.4 ; 0.002 [0.008] (0.002; 0) / 40.0 | 1.00 / 18.0 ; 0.81 / 39.0 ; 0.000 [0.006] (0.112; 0) / 39.8 | 1.00 / 20.7 ; 0.91 / 35.6 ; 0.000 [0.005] (0.000; 0) / 40.0 | 0.89 / 28.9 ; 0.80 / 37.7 ; 0.000 [0.005] (0.000; 0) / 40.0 |
| equal | 1.00 / 15.4 ; 0.86 / 36.1 ; 0.000 [0.005] (0.000; 0) / 40.0 | 1.00 / 15.3 ; 0.93 / 35.6 ; 0.002 [0.008] (0.002; 0) / 40.0 | 1.00 / 17.3 ; 0.69 / 39.0 ; 0.000 [0.006] (0.093; 0) / 39.8 | 1.00 / 20.1 ; 0.86 / 36.2 ; 0.000 [0.005] (0.000; 0) / 40.0 | 0.89 / 28.3 ; 0.74 / 37.9 ; 0.000 [0.005] (0.000; 0) / 40.0 |

Ranges over the laws:

- fixed: power 0.89–0.98 at f = 1, 0.93–1.00 at f = 0.5; seeds 40.0–40.0 / 40.0–40.0; size ≤ 0.002 [bound ≤ 0.008]
- registered: power 0.80–0.96 at f = 1, 0.89–1.00 at f = 0.5; seeds 35.4–39.0 / 16.3–28.9; size ≤ 0.002 [bound ≤ 0.008]
- equal: power 0.69–0.93 at f = 1, 0.89–1.00 at f = 0.5; seeds 35.6–39.0 / 15.3–28.3; size ≤ 0.002 [bound ≤ 0.008]

<!-- /seed designs -->

| option | seeds | size | outcome |
|---|---|---|---|
| fixed 40 | 40 | generated block | the baseline |
| (a) per-seed interpolant optima, t on their slopes | 15–31 at f = 1 | 0.74 on the double well | rejected: a per-seed argmin's mean is not the estimand |
| (a) one parabola per width, delta-method t on the vertex slope | > 64 (cubic) or 2–3 | 1.00 on the double well | rejected: the vertex's shape bias |
| (b) blinded re-estimation from seeds 1–3 | E 15 / 36 at f = 0.5 / 1 | ≤ 0.005 (level by construction) | rejected: power 0.55 / 0.65 / 0.08 on the divergence laws and the double well at f = 0.5 |
| (c) looks at equal shares | generated block | generated block | rejected: less power than the registered spending's on every law at f = 1 |
| **(c) looks at 1 / 3 / 6 / 10 twentieths** | generated block | generated block | **registered** |

(a) and (b) were simulated at 100 and 200 draws by code removed after the decision (`seed_design.py` in the frozen version of that date).

**Registered (2026-11-13, before any run): (c) weighted-Bonferroni looks, with (d) the EMA loss.**

- **Rule** (`plan.look`, `plan.stops`). A gated cell (Engine, SP) runs its compared seeds 2..n + 1 in looks n ∈
  `plan.LOOKS` = 8, 16, 24, 40. Look k runs gate 2.1 at `plan.SPENDING`[k] = 1, 3, 6, 10 twentieths of the level (every
  share of `verdicts.DRIFT_LEVELS` scaled, `plan.look_levels`): 0.0025, 0.0075, 0.015, 0.025. The cell stops at the
  first look whose gate passes or whose verdict comes without the test (beyond grid, diverged, no test). W2 is relisted
  look by look (`plan.EXTENDING`). μP keeps 3 seeds (descriptive). No futility stop.
- **Level (proof, a weighted Bonferroni).** Each look's gate has level ≤ its share × 0.05 (the gate's level is the sum
  of its tests' levels at any n, `claims.DRIFT_LEVEL`), so P(the test passes at some look under the null) ≤ 0.05 by the
  union bound, however the looks correlate. It is not an O'Brien–Fleming boundary: the looks' joint law is not used, so
  the bound is conservative. It bounds the test's passes only: "beyond grid, consistent" (a baseline's predicted drift
  leaving seed 1's extended grid) is a seed-1 decision with no level, as in the fixed design.
- **Power** (generated block, 300 draws per cell, se ≤ 0.03). At f = 1 the looks lose up to 9 points of power against
  the fixed 40 seeds, the price of the early looks' level; the double well and the divergence law stay well below 0.95
  in every design. At f = 0.5 the looks spend about 16–29 seeds against 40 at nearly the same power. Under the null
  almost every draw runs to 40. At look 8 a per-width sign test runs at 0.005/20/4, below the least one-sided p of 8
  seeds (2⁻⁸): a width whose block holds a diverged compared run cannot pass before look 16.
- **Size** (generated block): the conditional pass rate and its one-sided 95% Clopper–Pearson bound over the null draws
  (independent at +τ and −τ); on the double well up to a tenth of the ±τ draws have their estimand inside ±τ and pass
  (the unconditional rate).
- **(d)** The EMA's lower noise turns into seeds through the early looks: the lower σ, the earlier a cell stops. It
  cannot be quantified without GPU runs.

## Statistics

- **Step conformance** (phase S, per architecture; `step_gate.gate`): the Engine's width gate. Per stepped read (a
  parameter's use), `validate.module_conformance`'s own row: the change of its output from its own part of one update
  on a 16-token probe (one sequence of the val split, drawn per seed and width; the update's batch, at the run's ε and
  βs, its targets `module_conformance`'s uniform classes), per seed the log-log slope over d256–d2048, minus the derived exponent, minus the sign law's finite-size term. The term is `SignAction.delivered`'s slope
  (`finite_width.report`, Adam's first step at its sign limit) at the ends of the bracket 1 ≤ P_eff ≤ the read's 16
  uses (stated, not derived: correlated uses can exceed their count), read at the ends' midpoint: [−0.019, −0.0005]
  per doubling at fan 256. A read is tested only where the ends differ by ≤ τ/4; the midpoint can then be off by half
  that width w, so the read's margin is τ − w/2 and a control's is its threshold plus w/2: the gate certifies
  |error| ≤ τ. A read with no law, a one-sided bound, a crossover or no calibration is reported. **Pass**: every
  stepped read tested or reported; every matrix class of the model (by whether its output and its input dims grow with
  width, `step_gate.matrix_class`) has a tested read; every tested read within its margin (TOST, t on the seeds'
  slopes, 0.05 a side; intersection-union, so no split); and the planted controls fire on the planted read, itself
  tested (the first matrix whose dims all grow with width; its lr exponent moved through the rules): shown beyond
  τ + w/2 on the planted side at ±¼ and beyond τ/2 + w/2 at ±⅛ (one-sided 0.05 each). The verdict prints the tested
  count and the reported reads with why. Only a run on the corpus at the plan's shape, widths, probe and seeds is the
  gate: any other (uniform random tokens, a dry run's shape) prints "dry run, not the gate" and passes nothing.
  each). Seeds: 8; where a tested read's slope sd exceeds 0.07, all conditions rerun at 80 (the extension reads the
  scatter only, independent of the mean for Gaussian slopes; the verdict is read once, at the final count). FAIL means
  not shown. The gate tests step one's exponents at init on the probe's law, not the trained optimum. Reported, not
  gated (`step_gate.in_run`): the same reads' change across updates 1, 8, 16 and 32 themselves of the W configuration
  (parameters before and after update k, the other classes held at their values before it; the trainer's batches,
  loss and schedule) on one held-out val sequence per seed, per unit of scheduled base lr, their slopes along width:
  the run's P_eff (256 × 1024 uses) is not bracketed, and the probe is no part of the update's batch.
- **Width drift, reported** (per architecture and arm; `plan.width_gate`): the argmin statistic decides nothing for
  the Engine or μP: their slope and bounds are one reported line each. It cannot see an exponent error of ⅛ at τ on
  any 64–2048 design (change log 2026-12-25). SP's "falls" keeps gate 2.1's test, `verdicts.optimum_drift`: the OLS
  slope over log₂ width of the argmins of the local interpolants through each width's expected losses, with the
  compared seeds on seed 1's finite block, a diverged run a missing value (`plan.gate_curve`). τ = h/(2D) with D =
  log₂(2048/256) = 3 doublings: τ = 1/12 octave per doubling. The predicted drift is the engine's (`predictions.drift`;
  the Engine against itself: "none", "undetermined" for an arm that steps a sign read, below). "none" passes when
  the slope is shown within ±τ (TOST); "falls" when its upper bound is below 0; "rises" when its lower bound is above 0
  (the same test on the negated lr axis); "mixed" and "undetermined" are reported without a test (slope and bounds
  descriptive, no verdict, also where an optimum lies beyond the extended grid). Each test is one-sided at the cell's
  stopping look's share ("Seeds"). FAIL means not shown (the bounds miss, or the data show no optimum,
  `verdicts.NoOptimum`), not shown to drift. Gated on the Engine and SP arms; μP's 3 seeds make its slope and bounds
  descriptive. A width whose optimum lies beyond its extended grid decides a tested prediction without the test:
  "beyond grid, consistent" where the prediction drifts that way (falls: below; rises: above), else FAIL.
- **Width-transfer headline** (`analyze.headline`; per architecture, baseline and width above the proxy): the Engine
  zero-shot along width (the architecture's engine rules at its own Engine proxy optimum) minus the baseline tuned on
  that architecture at that width, seed-1 tuned (seed 1's best there, `plan.optimum`), paired over the first look's 8
  compared seeds (μP's 3; `plan.fixed_seeds`: fixed before any data, so no gate's stopping selects them). Both lrs are
  selected on seed 1 alone, which no comparison reads: the estimand is the baseline at its seed-1-tuned lr, not at its
  true optimum, E[L(Engine) − L(baseline) | both finish] on those seeds. A diverged Engine seed fails the verdict; a
  seed where only the baseline diverged is dropped and counted, reported beside the Engine's divergence bound (none of
  n seeds diverged: its rate ≤ 1 − 0.05^(1/n) one-sided, 31% at 8, 63% at 3, if the seeds diverge as i.i.d. Bernoulli
  draws). Verdict, one-sided at 0.05 (`verdicts.non_inferior`): "superior" (shown below 0), "non-inferior" (shown below
  Δ) or "not shown"; Δ = κ_lcb h²/8, the release's rule (`analyze.margin`: the curvature's 0.95 lower bound from the
  architecture's Engine on the first look's 8 seeds at the proxy anchor, for every baseline, μP's 3-seed comparison
  included; none without a positive bound). Per comparison (architecture, baseline, width), conditional on the seed-1
  selection, if the finished pairs' differences are i.i.d. Gaussian and so are the proxy second differences Δ reads,
  the paired t-test is exact and Δ's bound holds at 0.05, so a "superior" or "non-inferior" declared falsely has
  probability ≤ 0.10 (union bound). False negatives ("not shown" for a true non-inferiority) are not controlled, and
  nothing is corrected across comparisons. No extra runs: seed 1's best lies in its block, where W2 runs the compared
  seeds. SP is gated; μP descriptive.
- A cell whose seed-1 grid diverged everywhere, or whose proxy optimum lies beyond its extended grid, is undetermined
  (`plan.Diverged`, `plan.BeyondGrid`): no later phase runs it.
- **Prediction rule** (the stated reading that turns exponents into drift directions; not a theorem): for an arm, δ_p is
  its update entry exponent minus the engine's along width, per trained parameter (`predictions.drift`). If the engine's
  coefficients keep the optimum fixed, a global base lr can follow only a compromise of the mismatched groups: its slope
  is read within [−max δ_p, −min δ_p]; "falls" if every nonzero δ_p is positive, "rises" if every one is negative,
  "mixed" otherwise, "none" if all vanish. Init mismatches and the engine's derived multipliers (`Derivation.factors`,
  which the baselines lack) are listed, not read.
- **Finite-width sign crossover** (`predictions.plateau`): the derived width exponents of a sign-like (Adam) step hold
  for step one's action only past each read's crossover, and P_eff and the meeting fan do not determine the
  width drift of the loss-optimal lr: an engine-rendered toy on its plateau drifts −0.27 / −0.17 octaves per doubling
  (an independent toy model). So no width drift is derived for an arm that steps a sign
  read, on or off its plateau: the Engine and μP (which carries the Engine's update exponents) are
  **undetermined, not tested**; no slope interval is registered and no verdict is given; the OLS slope and its
  bounds are reported descriptively where the data show an optimum, and no slope refutes an engine exponent. The
  plateau is reported as a necessary condition: every stepped sign read (enumerated from the graph) at its hard use
  count at the run's shape, T = 256 × 1024: h = (π/2)T − 1 ≈ 412,000, slope onset at τ ≈ 2.06·10⁶ against fans
  256-704 (T is a threshold, not a bound on every input law: correlated uses can exceed it). SP stays
  "falls" by its update mismatch, but the same underived drift rides on every Adam arm, so a "falls" pass does not
  isolate SP's mismatch from it (testing SP against the Engine's measured slope is an open item).
  Advisory, not a test: the step-one meeting fans measured on dense's Engine arm at this shape are 61-122 (an
  independent check of the crossover demo); a step-one count does not bound the trained one.
- `python -m experiments.demos.analyze --root ROOT` computes every verdict; a section still waiting for runs says which.

## Predictions

<!-- predictions: generated by `python -m experiments.demos.predictions --write`; do not edit -->

τ = 0.08333 octaves per doubling (`verdicts.drift_tolerance` over log₂(2048/256) doublings).

### Width transfer, per variant

| variant | stated | arm | axis | predicted optimum drift | exponent-mismatch slope interval | mismatched updates | engine factors (unread) |
|---|---|---|---|---|---|---|---|
| dense | 162 | Engine | width | undetermined | not derived |  |  |
| dense |  | SP | width | falls | [-1, 0] | `blocks.0.mixer.wk.weight` 1, `blocks.0.mixer.wo.weight` 1, `blocks.0.mixer.wq.weight` 1, `blocks.0.mixer.wv.weight` 1, `blocks.0.mlp.w1.weight` 1, `blocks.0.mlp.w2.weight` 1, `blocks.0.mlp.w3.weight` 1, `blocks.1.mixer.wk.weight` 1, `blocks.1.mixer.wo.weight` 1, `blocks.1.mixer.wq.weight` 1, `blocks.1.mixer.wv.weight` 1, `blocks.1.mlp.w1.weight` 1, `blocks.1.mlp.w2.weight` 1, `blocks.1.mlp.w3.weight` 1, `blocks.2.mixer.wk.weight` 1, `blocks.2.mixer.wo.weight` 1, `blocks.2.mixer.wq.weight` 1, `blocks.2.mixer.wv.weight` 1, `blocks.2.mlp.w1.weight` 1, `blocks.2.mlp.w2.weight` 1, `blocks.2.mlp.w3.weight` 1, `blocks.3.mixer.wk.weight` 1, `blocks.3.mixer.wo.weight` 1, `blocks.3.mixer.wq.weight` 1, `blocks.3.mixer.wv.weight` 1, `blocks.3.mlp.w1.weight` 1, `blocks.3.mlp.w2.weight` 1, `blocks.3.mlp.w3.weight` 1, `out.weight` 1 |  |
| dense |  | μP | width | undetermined | not derived |  |  |

Hard-uses crossovers at the run's shape (`plateau`; a necessary condition for any width-drift prediction, not a sufficient one: a sign-stepped arm's "none" is undetermined):

- dense, width: 29 of 29 stepped sign reads off their plateau (fans 256-704, slope onsets 2.059e+06-2.059e+06)

<!-- /predictions -->

## Compute

`python -m experiments.demos.plan cost --seeds N ...` prints the planned GPU-hours per architecture and phase at N
compared seeds per gated cell (`sweep.config_gpu_hours`'s FLOP model at its assumed MFU, H100 bf16 peak 989 TF/s, 15%
contingency) and their cost at $2 and $1.5 per GPU-hour, before divergences; the EMA's second final evaluation (10·2²⁰
tokens forward, ≈ 2.5% of a run's training FLOPs) is not counted. The smoke phase measures the MFU (`plan mfu`).
Running it: `vast/README.md`.

Per architecture the phases give the same runs: 2,611 at 40 compared seeds per gated cell (every cell to the last
look, as under the null; W2 2,427 of them), 1,171 at 16 (the cubic law's expectation at half the registered noise).
DeepSeek and K3 cost more per step (routed experts, mHC streams, MLA, the KDA scan). With contingency, before
extensions:

| architecture | priced as | GPU-h at 40 / 16 | $ at $2 (40 / 16) |
|---|---|---|---|
| dense | `plan.config` | 202 / 92 | 405 / 185 |
| DeepSeek-V4.1-Flash | the release's `DeepSeekV41` (arch `deepseek`, 8 experts, half Llama's assumed MFU) at the demos' shapes | 540 / 246 | 1,080 / 492 |
| Kimi K3 | not priced: no FLOP model for its MoE and MLA | — | — |

DeepSeek's row was priced on 2026-12-01 with `sweep.config_gpu_hours` at a stand-in config that is not in the plan; it
is re-derived by `plan cost` once its gate passes. Priced subtotal (dense and DeepSeek) at 40 seeds: about 740 GPU-h,
$1.5k at $2 (at 16: 340 GPU-h, $680). Whether all three fit the owner's budget of about $2.5k stays open until K3 is
priced.

## Change log

- 2026-11-12: registered.
- 2026-11-12, before any run: arm (d) across each pair registered, κ at init from `cross_arch.architecture_part`,
  on per-group optima of both variants; not run until its preconditions hold.
- 2026-11-13, before any run: depth fixed at 4 and untraced (the engine traces width and the ablation axis only);
  TOKENS 2²⁸ → 2²⁷; compared seeds 16 → 40 (Engine, SP), μP 3 and descriptive (the owner's budget); edge optima
  extended up to 3 times, then "beyond grid"; μP's proxy runs are SP's; X drops seed 1; the headline comparison
  added; refused variants have no runs; the predictions generated and frozen.
- 2026-11-13, before any run: arm (d)'s inputs frozen (`arm_d_inputs.json`, generated block), its conversion and
  verdict committed (`arm_d.py`), a per-group lr in the runner (`RunConfig.group_lr`) and phase D; no registered pair can
  fire (qk_norm vacuous, decay unconverted, granularity pending a depth-4 derivation and the route's step).
- 2026-11-13, before any run, the owner's new scope: the QK-norm, decay and granularity pairs replaced by three
  architectures (dense, 3:1 GDN and KDA hybrids) and the cross-architecture headline (the Engine's base lr tuned once on
  dense, Δ = κ_lcb h²/8 non-inferiority against SP / μP tuned per condition); X now runs only the hybrids' Engine at
  dense's optimum; compared seeds run in looks 8 / 16 / 24 / 40 ("Seeds"); every
  verdict reads the EMA weights' loss; predictions and arm (d)'s inputs regenerated for dense → hybrid (no pair fires).
- 2026-11-13, before any run: blinded re-estimation of the compared seeds replaced by looks at
  1 / 3 / 6 / 10 twentieths of the level, for the "Seeds" table's power on the divergence laws and the double well; the
  headline, Δ and the cross-architecture cost read the first look's 8 seeds, not a gate-selected count.
- 2026-11-14, before any run (independent review): the looks named for what they are, a weighted Bonferroni
  (not O'Brien–Fleming), and resimulated at 300 draws through the shipped `plan.look`; the rule diff by structural role
  (`roles.role_writes`), not by name; the Engine's predicted drift its own (`predictions.drift`, "none"); a gate fails
  only on the data's `verdicts.NoOptimum`; every verdict reads the loss through `plan.loss`; arm (d)'s block one line per
  pair; the rejected seed options' code removed; a seed-1 block under 3 points is a FAIL decided without the test
  (`verdicts.NoOptimum` in the gate).
- 2026-11-18, before any run: predictions and arm (d)'s inputs regenerated on the current engine (its ε sizing,
  κ particle-bias refusal and gates): KDA's `f_down` / `f_up` ε exponents and the stated sets move; no pair fires.
- 2026-11-24, before any run (owner decision after an independent review): arm (d)'s κ is an estimate, not certified.
  The conversion applies the κ_g/κ_h finite-2V estimate with its Monte Carlo SE, probed at 1 sequence (the only batch
  whose gate regression clears by count at V = 64; not run end to end), not 256, on production rows independent
  of the pilot that fixes the step and the controls; the legacy bound is not run. κ is uncertified at any R. The
  tolerance (on the band's farthest endpoint) and the regret logic are kept, on the estimated band; the power screen
  is best case. The committed export's fields were renamed to this schema by hand (its refusals unchanged, all κ
  undetermined); it stays stale.
- 2026-11-24, before any run (independent review of the crossover demo): a "none" width drift needs every stepped sign
  read past its hard-uses crossover at the run's shape (`predictions.plateau`); none is, so the Engine and μP cells on
  dense, GDN and KDA are undetermined, not tested; SP's "falls" stands.
- 2026-11-24, before any run (second review): the crossover gate enumerates every stepped sign read from the
  graph; an undetermined cell registers no slope interval and gets no verdict, its slope and bounds descriptive.
- 2026-11-24, before any run (a second independent review of the crossover demo): a sign-stepped arm's "none" is
  undetermined on or off its plateau (P_eff does not fix the optimum's drift); the plateau is reported as a necessary
  condition.
- 2026-12-01, before any run (owner decisions 2026-11-27 and 2026-12-01): the cross-architecture claim dropped. No base
  constant crosses architectures: each architecture tunes its base lr at its own proxy and transfers zero-shot along
  width (the headline, "Statistics"). Removed: the cross-architecture headline and cost, phase X, arm (d) with its
  export (`arm_d_inputs.json`, `cross_arch.architecture_part`), phase D and the runner's per-group lr, the GDN and KDA
  hybrids with `plan.config`'s halved micro-batch for delta-mixer patterns. Architectures:
  dense, DeepSeek-V4.1-Flash and Kimi K3 (reduced), each behind its readiness gate ("Architectures and readiness"):
  dense ready, the other two not. Predictions regenerated for dense alone (its entry unchanged); compute re-derived per
  architecture.
- 2026-12-01, before any run (independent reviews): the headline's baseline lr is selected on seed 1 (its best
  at that width), not on the compared seeds' mean, which gave no bound on the following t-test; level ≤ 0.10 for that
  estimand, no extra runs. Δ keeps κ's lower bound only (its upper bound served arm (d)). K3's cost is left unpriced.
- 2026-12-01, before any run (a third review): the headline's ≤ 0.10 is per comparison and assumes Gaussian
  independent paired differences and proxy second differences; its estimand is conditional on both runs finishing,
  baseline-only divergences dropped, counted and reported beside the Engine's divergence bound; "seed-1 tuned" named
  in the table.
- 2026-12-01, before any run (a fourth review): the ≤ 0.10 bounds false declarations only, given the seed-1
  selection and i.i.d. Gaussian draws; the divergence bound assumes i.i.d. Bernoulli divergences; Δ reads the 8 Engine
  proxy seeds for every baseline; an Engine divergence fails the verdict even without Δ.
- 2026-12-09, before any run (engine updated): readiness statuses updated. DeepSeek's width targets apply
  given their premises, K3's apply, and both have a release-tier gate (the replica coverage test); both
  stay not ready on it (lost coverage; DeepSeek also listed width misses). No plan change.
- 2026-12-09, before any run (review): the readiness table cites its counts' sources. No plan change.
- 2026-12-25, before any run (finding F200-V20, branch `fleet/V20`, and a design review; registered, the owner's
  decision of the same day): the Engine's width gate is step conformance (phase S), not the
  argmin optimum's drift. Reason: on an SGD MLP with a planted lr-exponent error the argmin sits on a plateau before a
  cliff (curvature share ≈ 0.04, so δ = ⅛ moves the slope by 0.005) and each cell's search adds 0.37 octave that
  seeds do not average (slope se ≥ 0.165 > 2τ): δ = ⅛ has power ≤ 0.34 at any seed count on any 64–2048 design, and
  paired seeds or sequential looks do not change that. Edits: question 2; phase S; "Statistics" (step conformance
  added, width drift a reported line); "Seeds" (the looks govern SP's "falls" only). No run, prediction or seed
  design changes. CPU dry run (`step_gate`, d64–d256, depth 2, vocab 512, head dim 16, uniform random tokens): at the
  16-token probe the brackets are 0.08 wide (> τ/4), so no sign read is tested and the gate fails by rule; at a
  4-token probe (brackets 0.019, the registered geometry's 0.018) its logic passes at 80 seeds (two reads' slope sd
  0.14 and 0.16; a dry run, not the gate): 16 reads tested, every matrix class among them, errors −0.023..+0.004,
  se ≤ 0.018, margins ≥ 0.074; controls +0.241 / −0.259 at ±¼ and +0.116 / −0.134
  at ±⅛, all four fired. In-run slopes (8 seeds, 128 uses): −0.39..−0.54 at update 1, −0.37..−0.54 at update 32.
