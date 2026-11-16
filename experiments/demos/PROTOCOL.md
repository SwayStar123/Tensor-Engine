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
- **Roles dense also has** (by structural role, `roles.role_writes`: the embedding, the MLPs and their norms, the
  final norm, the head, the hybrid's attention block and its norm, and the delta mixers' output projection, which shares
  the MLP down projection's role): the dense base lr times the hybrid's own engine coefficient. Every role both have
  gets dense's rule exactly ("Predictions": 0 of 12 differ).
- **Roles only the hybrid has** (GDN `a_proj`; KDA `f_down`, `f_up`; the delta mixers' q / k / v / β / gate
  projections, convolutions, decay bias and their block's norm): the engine's rule with the dense global base lr. The
  engine gives each a rule relative to the shared base (`f_up`, the convolutions, the decay bias and the delta block's
  norm width exponent 0, `f_down` an output-like one, the rest hidden-like), so none needs a constant of its own.
  Stated: the O(1) per-group constants are equal, the convention the dense tuning itself rests on (one global base lr,
  no per-group tuning).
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
0.1, 2% warmup then cosine to 10%. Only the base lr is tuned. The headline's Engine lr is tuned on dense's proxy only
(each hybrid's own proxy optimum centres its width grids and prices the transfer, "Statistics"); SP's and μP's are tuned
per condition (architecture and width). An engine run refuses to start on any unresolved issue or undetermined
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

Gate 2.1's test and τ are unchanged; its level is spent over looks. The calibration laws assume a noise-to-curvature
ratio r = σ/(κh²) (0.3 on the cubic family: sd 0.3, κh² = 1, before the per-seed tilt); at that noise the fixed 40 seeds
reach 0.87–0.97 power (the "fixed 40" row below; `python -m experiments.demos.power` prints the seeds each law needs).
`python -m experiments.demos.seed_design run` simulates the Engine's TOST through the shipped path (`power.sequential`:
`plan`'s runs and extensions, `plan.width_gate`, `plan.look`), each law's noise sd and tilt scaled by f (f = 1: the
registered laws); the +τ and −τ draws are independent. The size is the pass rate among the ±τ draws whose estimand on
the blocks the runs choose is in the null (|θ| ≥ τ); on the double well some ±τ draws' estimand lies inside ±τ, so its
unconditional pass rate is higher. SP's one-sided null under the looks is not simulated. `seed_designs.json` holds the
results and the hashes of the code and predictions they come from; `test_seed_designs_block_is_current` checks both the
block and the hashes, so a change to the gate, the plan or the laws makes them stale.

<!-- seed designs: generated by `python -m experiments.demos.seed_design run`; do not edit -->

300 draws per law and drift, seed 7. Per law: power at drift 0 / mean compared seeds there, at f = 0.5 and f = 1; the same at drift 0.6τ (f = 0.5); at drift ±τ (f = 1), the size among draws whose estimand is in the null [its 95% upper bound] (unconditional pass rate; draws decided without the test, left out of the size) / mean seeds.

| design | cubic | edge | quartic | mnar | diverge |
|---|---|---|---|---|---|
| registered | 1.00 / 16.4 ; 0.93 / 34.8 ; 0.86 / 33.3 ; 0.000 [0.005] (0.000; 0) / 40.0 | 1.00 / 16.2 ; 0.94 / 34.5 ; 0.89 / 32.0 ; 0.000 [0.005] (0.000; 0) / 40.0 | 1.00 / 17.5 ; 0.83 / 38.7 ; 1.00 / 18.6 ; 0.000 [0.006] (0.090; 0) / 39.7 | 1.00 / 21.4 ; 0.93 / 35.3 ; 0.86 / 33.5 ; 0.000 [0.005] (0.000; 0) / 40.0 | 0.93 / 28.9 ; 0.85 / 37.1 ; 0.81 / 36.3 ; 0.000 [0.005] (0.000; 0) / 40.0 |
| no-futility | 1.00 / 16.4 ; 0.93 / 34.8 ; 0.86 / 33.3 ; 0.000 [0.005] (0.000; 0) / 40.0 | 1.00 / 16.2 ; 0.94 / 34.5 ; 0.89 / 32.0 ; 0.000 [0.005] (0.000; 0) / 40.0 | 1.00 / 17.5 ; 0.83 / 38.7 ; 1.00 / 18.6 ; 0.000 [0.006] (0.090; 0) / 39.7 | 1.00 / 21.4 ; 0.93 / 35.3 ; 0.86 / 33.5 ; 0.000 [0.005] (0.000; 0) / 40.0 | 0.93 / 28.9 ; 0.85 / 37.1 ; 0.81 / 36.3 ; 0.000 [0.005] (0.000; 0) / 40.0 |

Ranges over the laws:

- registered: power 0.83–0.94 at f = 1, 0.93–1.00 at f = 0.5; seeds 34.5–38.7 / 16.2–28.9; at 0.6τ power 0.81–1.00, seeds 18.6–36.3; size ≤ 0.000 [bound ≤ 0.006]
- no-futility: power 0.83–0.94 at f = 1, 0.93–1.00 at f = 0.5; seeds 34.5–38.7 / 16.2–28.9; at 0.6τ power 0.81–1.00, seeds 18.6–36.3; size ≤ 0.000 [bound ≤ 0.006]

<!-- /seed designs -->

Earlier designs on the same draws (300 per law and drift, seed 7: generated at 67c65b0, whose code ran them), as
power at f = 1 / mean seeds there, f = 0.5's seeds, the size [95% bound] and the null's mean seeds:

| design | cubic | edge | quartic | mnar | diverge |
|---|---|---|---|---|---|
| fixed 40 | 0.95 / 40 ; 40 ; 0.000 [0.005] ; 40 | 0.97 / 40 ; 40 ; 0.002 [0.008] ; 40 | 0.89 / 40 ; 40 ; 0.000 [0.006] ; 40 | 0.95 / 40 ; 40 ; 0.000 [0.005] ; 40 | 0.87 / 40 ; 40 ; 0.000 [0.005] ; 40 |
| weighted Bonferroni 1 / 3 / 6 / 10 twentieths | 0.92 / 35.4 ; 16.4 ; 0.000 [0.005] ; 40.0 | 0.93 / 35.1 ; 16.2 ; 0.000 [0.005] ; 40.0 | 0.80 / 38.8 ; 17.6 ; 0.000 [0.006] ; 39.8 | 0.92 / 35.8 ; 21.4 ; 0.000 [0.005] ; 40.0 | 0.79 / 37.5 ; 28.9 ; 0.000 [0.005] ; 40.0 |

| option | seeds | size | outcome |
|---|---|---|---|
| fixed 40 | 40 | table above | the baseline |
| (a) per-seed interpolant optima, t on their slopes | 15–31 at f = 1 | 0.74 on the double well | rejected: a per-seed argmin's mean is not the estimand (findings 2026-11-07) |
| (a) one parabola per width, delta-method t on the vertex slope | > 64 (cubic) or 2–3 | 1.00 on the double well | rejected: the vertex's shape bias |
| (b) blinded re-estimation from seeds 1–3 | E 15 / 36 at f = 0.5 / 1 | ≤ 0.005 (level by construction) | rejected: power 0.55 / 0.65 / 0.08 on the divergence laws and the double well at f = 0.5 |
| (c) looks at equal shares | 67c65b0's block | 67c65b0's block | rejected: less power than the registered spending's on every law at f = 1 |
| (c) looks at 1 / 3 / 6 / 10 twentieths, weighted Bonferroni | table above | table above | replaced (2026-11-15, awaiting owner confirmation): the exact boundaries spend the same cumulative level |
| (e) exact boundaries at cumulative shares n/40 | pilot | pilot | rejected by the pre-stated criterion: more seeds at drift 0 |
| (f) futility once the bounds' centre is outside ±τ | pilot | pilot | rejected (exploratory): power 0.07–0.90 at f = 1 |
| (g) futility once the bounds exclude drift 0 | 80 draws | level kept | replaced on review: it costs power wherever θ ∈ (0, τ) (cubic, 0.6τ, f = 0.5: 0.86 → 0.78) |
| **(c) exact boundaries at cumulative 1 / 4 / 10 / 20 twentieths, futility once the bounds exclude every passing drift** | generated block | generated block | **proposed** |

(a) and (b) were simulated at 100 and 200 draws by code removed after the decision (`seed_design.py` at 510ace7).
The pilot (60 held-out draws per law and drift, seed 11, `seed_design.py` at d27b867) fixed (e) and the futility rule
before the 300-draw run, by criteria stated before it ran: among exact spendings, the fewest mean seeds at drift 0 (over
the laws and f) with power at f = 1 at least the weighted Bonferroni's on every law (registered 28.0, (e) 28.2: both
qualify); a futility rule whose power cost at drift 0 is bounded by the level (bounds excluding 0, (g)) over one that
is not. The independent review then found (g)'s cost inside ±τ (shipped path, 80 draws, seed 7): the TOST's alternative
is all of |θ| < τ, so the stop now waits until the bounds exclude all of it.

**Registered (2026-11-13, before any run): (c) looks, with (d) the EMA loss; boundaries and futility proposed
2026-11-15 (awaiting owner confirmation).**

- **Rule** (`plan.look`, `plan.stops`). A gated cell (Engine, SP) runs its compared seeds 2..n + 1 in looks n ∈
  `plan.LOOKS` = 8, 16, 24, 40. Each of gate 2.1's tests spends `plan.SPENDING` = 1, 4, 10, 20 twentieths of its level
  by look 1..4, cumulatively (`plan.SCHEDULE`, `sequential.Looks`): look k's t and sign boundaries are those whose
  crossing probability by look k under the looks' joint law is that share of the test's level (`sequential.t_levels`,
  `sequential.sign_counts`). The cell stops at the first look whose gate passes, whose verdict comes without the test
  (beyond grid, diverged, no test), or whose bounds on θ exclude every drift its prediction passes at (`plan.futile`,
  `plan.PASSING`: "none" ±τ, "falls" below 0, "rises" above 0; L ≥ the region's top or U ≤ its bottom; FAIL). W2 is relisted look by look (`plan.EXTENDING`). μP keeps 3 seeds
  (descriptive).
- **Boundaries** (nominal one-sided levels, look 1 / 2 / 3 / 4, against the weighted Bonferroni's): slope t (0.0015)
  7.5e-5 / 2.29e-4 / 5.08e-4 / 8.73e-4 (Bonferroni 7.5e-5 / 2.25e-4 / 4.5e-4 / 7.5e-4); gap t at 7 points (8.6e-4)
  4.29e-5 / 1.30e-4 / 2.86e-4 / 4.89e-4 (… / 2.57e-4 / 4.29e-4); joint t (0.015) 7.5e-4 / 2.37e-3 / 5.52e-3 / 9.82e-3
  (… / 4.5e-3 / 7.5e-3); slope signs (1/1600) counts 9 / 16 / 21 / 31 (Bonferroni 32 at look 4); gap signs at 7 points
  (1/11200) 9 / 16 / 22 / 33 (Bonferroni 17 at look 2: none).
- **Level (proof).** A wrong pass at some look needs some test to reject at the true argmin m*: a width's slope or gap
  t, its certified-sign count, or the joint t at m* ("Gate 2.1, size and power", release PROTOCOL). Each is a one-sided
  test of a per-seed functional fixed by seed 1's block (chosen before the compared seeds), mean ≤ 0 under the null,
  over the nested seeds 2..n + 1. Under `assumptions.GAUSSIAN_DRIFT_SEEDS` a t whose support every seed observes is the
  latent t, whose joint law over the looks is pivotal at mean 0 and crosses less at a lower mean (each t rises with a
  shift of every seed); once a seed misses the support it stays missed, and the certified count is at most the latent
  count, a binomial walk at p ≤ ½ crossing at most as at ½. So P(a wrong pass at some look) ≤ Σ over tests of each
  sequence's crossing probability, each ≤ its level: ≤ 0.05, as at a fixed n. The t's crossing probability is a
  recursion on its cosine with the all-ones vector (`sequential.exceed`; the norm is independent of the direction),
  computed on 400 bins and charged its distance to 200 bins' (midpoint error O(h²), so about 3× the error; 400 bins
  cross less than 200); each look's boundary is the largest nominal level keeping that charged crossing within the
  share, never below the Bonferroni increment. The t boundaries' level therefore rests on that charge, an approximation
  of the numerical error, not a certified bound; `tests/test_sequential.py` checks it by Monte Carlo at 0.05 (2 × 10⁶
  draws) and at 5 × 10⁻⁴ (2 × 10⁷ draws, the exact marginals as control variates). The counts are exact (enumerated
  there). The futility stop only removes passes, so it keeps every level whatever its rule, SP's one-sided cell
  included. At any θ where the cell's prediction passes, the bounds exclude θ before the last look (L > θ or U < θ)
  with probability at most the level spent by look 3 by the excluding side (0.05 × ½ per side): that bounds the
  stop's power cost on every alternative. "beyond grid, consistent" is a seed-1 decision with no level, as in the fixed design.
- **Power** (generated block, 300 draws per cell, se ≤ 0.03; paired with the table above). At f = 1 the exact
  boundaries gain 1–6 points over the weighted Bonferroni (0.83–0.94 against 0.79–0.93; the fixed 40 seeds' 0.87–0.97)
  at 0.1–0.6 fewer seeds; at f = 0.5 the same seeds (16–29) and power except the divergence law (0.93 against 0.89).
  At 0.6τ (f = 0.5) power is 0.81–1.00 at 18.6–36.3 seeds. The futility stop fires in no simulated cell (identical
  rows): at ±τ, 0.6τ and 0 the bounds never exclude every passing drift before the last look, so the null still runs to
  40 seeds (39.7 on the double well); it ends a cell only well beyond τ (cubic at 1.5τ, f = 0.5: look 24). At look 8 a
  per-width sign test cannot cut (its count 9 exceeds 8 seeds).
- **Size** (generated block): the conditional pass rate and its one-sided 95% Clopper–Pearson bound over the null draws
  (independent at +τ and −τ): 0 of 525–600 in every cell, bound ≤ 0.006; on the double well up to a tenth of the ±τ
  draws have their estimand inside ±τ and pass (the unconditional rate).
- **(d)** The EMA's lower noise turns into seeds through the early looks: the lower σ, the earlier a cell stops. It
  cannot be quantified without GPU runs.

## Statistics

- **Width drift** (per architecture and arm; `plan.width_gate`): gate 2.1's test, `verdicts.optimum_drift`: the OLS
  slope over log₂ width of the argmins of the local interpolants through each width's expected losses, with the
  compared seeds on seed 1's finite block, a diverged run a missing value (`plan.gate_curve`). τ = h/(2D) with D =
  log₂(2048/256) = 3 doublings: τ = 1/12 octave per doubling. The predicted drift is the engine's (`predictions.drift`;
  the Engine against itself: "none"). "none" passes when the slope is shown within ±τ (TOST); "falls" when its upper
  bound is below 0; "rises" when its lower bound is above 0 (the same test on the negated lr axis); "mixed" is reported
  without a test. Each test is one-sided at the cell's stopping look's share ("Seeds"). FAIL means not shown (the bounds
  miss, or the data show no optimum, `verdicts.NoOptimum`), not shown to drift. Gated on the Engine and SP arms; μP's 3
  seeds make its slope and bounds descriptive. A width whose optimum lies beyond its extended grid decides without the
  test: "beyond grid, consistent" where the prediction drifts that way (falls: below; rises: above), else FAIL.
- **Cross-architecture headline** (`analyze.headline`; per architecture, baseline and width; dense above the proxy,
  each hybrid at every width): the Engine zero-shot from dense (the architecture's engine rules at dense's Engine proxy
  optimum) minus the baseline tuned on that architecture at that width (the best seed-mean point of its compared block,
  chosen on the same seeds, which favours it), paired over the first look's 8 compared seeds (μP's 3;
  `plan.fixed_seeds`: fixed before any data, so no gate's stopping selects them). Verdict, one-sided at 0.05
  (`verdicts.non_inferior`): "superior" (shown below 0), "non-inferior" (shown below Δ) or "not shown"; Δ = κ_lcb h²/8,
  the release's rule (`analyze.margin`: the curvature's 0.95 lower bound from the architecture's Engine on those seeds at
  the proxy anchor; none without a positive bound). Δ's own bound holds at 0.05, so the level is ≤ 0.10. SP is gated;
  μP descriptive.
- **Cross-architecture cost** (`analyze.cross_costs`; per hybrid and width): the hybrid's Engine at dense's proxy optimum
  minus at its own, paired over the same 8 seeds (`verdicts.interval`), with its diverged count, and the octaves from
  dense's optimum to the hybrid's own. Reported, not a gate.
- A cell whose seed-1 grid diverged everywhere, or whose proxy optimum lies beyond its extended grid, is undetermined
  (`plan.Diverged`, `plan.BeyondGrid`): no later phase runs it.
- **Prediction rule** (the stated reading that turns exponents into drift directions; not a theorem): for an arm, δ_p is
  its update entry exponent minus the engine's along width, per trained parameter (`predictions.drift`). If the engine's
  coefficients keep the optimum fixed, a global base lr can follow only a compromise of the mismatched groups: its slope
  is read within [−max δ_p, −min δ_p]; "falls" if every nonzero δ_p is positive, "rises" if every one is negative,
  "mixed" otherwise, "none" if all vanish. Init mismatches and the engine's derived multipliers (`Derivation.factors`,
  which the baselines lack) are listed, not read.
- `python -m experiments.demos.analyze --root ROOT` computes every verdict; a section still waiting for runs says which.

## Arm (d): theory-converted constants across a pair (d-init)

The release's arm (d) (`experiments/release/PROTOCOL.md`; `docs/research/cross_arch_conversion.md` §6, Theorem S's
second form) on each `plan.PAIRS` pair, A → B, Engine arm, at the proxy, with κ at init from the engine (d-init) in
place of a measured κ. Registered, not run: a pair runs only once its preconditions hold (below, generated). Today
neither pair can: κ is undetermined at every hybrid group (the delta mixers' L2 `normalize` has no first-step rule).
Another lead (`cl-134b-first-step`, stacked on #233) adds the L2 `normalize` and `delta_rule` first steps; once it
lands, regenerating the export says whether the pairs fire.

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
  scan step after the one before (A and B side by side), then B's runs, then d1's best. Per pair below; the groups,
  matches and κ are in `arm_d_inputs.json`.

<!-- arm (d) inputs: generated by `python -m experiments.demos.architecture_part --write`; do not edit -->

- **dense → gdn**: cannot fire: no group is converted (gated 12, unmatched 41, κ undetermined 7; first-step constants refused: first-step coefficients of normalize: an L2 norm). Runs 694, 10.5 GPU-h before extensions.
- **dense → kda**: cannot fire: no group is converted (gated 12, unmatched 44, κ undetermined 7; first-step constants refused: first-step coefficients of normalize: an L2 norm). Runs 718, 10.9 GPU-h before extensions.

<!-- /arm (d) inputs -->

## Predictions

<!-- predictions: generated by `python -m experiments.demos.predictions --write`; do not edit -->

τ = 0.08333 octaves per doubling (`verdicts.drift_tolerance` over log₂(2048/256) doublings).

### gdn: dense (A) → gdn (B)

- Engine rule diff by structural role (`roles.role_writes`, names unread): 0 of 12 roles both have differ (39 groups of A, 27 of B); roles only in A: 0, only in B: 11 (33 groups).
  - only in B: `blocks.0.attn_norm.weight` and 2 more: init_std 1, lr B^(1/2) D^(-1/2), eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2)
  - only in B: `blocks.0.mixer.wq.weight` and 2 more: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
  - only in B: `blocks.0.mixer.q_conv` and 2 more: init_std 1, lr B^(1/2) D^(-1/2), eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2)
  - only in B: `blocks.0.mixer.wk.weight` and 2 more: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
  - only in B: `blocks.0.mixer.k_conv` and 2 more: init_std 1, lr B^(1/2) D^(-1/2), eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2)
  - only in B: `blocks.0.mixer.wv.weight` and 2 more: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
  - only in B: `blocks.0.mixer.v_conv` and 2 more: init_std 1, lr B^(1/2) D^(-1/2), eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2)
  - only in B: `blocks.0.mixer.b_proj.weight` and 2 more: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
  - only in B: `blocks.0.mixer.a_proj.weight` and 2 more: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
  - only in B: `blocks.0.mixer.decay_bias` and 2 more: init_std 1, lr B^(1/2) D^(-1/2), eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2)
  - only in B: `blocks.0.mixer.g_proj.weight` and 2 more: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
- Cross-architecture (B at A's proxy base lr): no engine prediction (the engine leaves the O(1) base constants open); measured and reported ("Statistics").

### kda: dense (A) → kda (B)

- Engine rule diff by structural role (`roles.role_writes`, names unread): 0 of 12 roles both have differ (39 groups of A, 27 of B); roles only in A: 0, only in B: 12 (36 groups).
  - only in B: `blocks.0.attn_norm.weight` and 2 more: init_std 1, lr B^(1/2) D^(-1/2), eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2)
  - only in B: `blocks.0.mixer.wq.weight` and 2 more: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
  - only in B: `blocks.0.mixer.q_conv` and 2 more: init_std 1, lr B^(1/2) D^(-1/2), eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2)
  - only in B: `blocks.0.mixer.wk.weight` and 2 more: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
  - only in B: `blocks.0.mixer.k_conv` and 2 more: init_std 1, lr B^(1/2) D^(-1/2), eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2)
  - only in B: `blocks.0.mixer.wv.weight` and 2 more: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
  - only in B: `blocks.0.mixer.v_conv` and 2 more: init_std 1, lr B^(1/2) D^(-1/2), eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2)
  - only in B: `blocks.0.mixer.b_proj.weight` and 2 more: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
  - only in B: `blocks.0.mixer.f_down.weight` and 2 more: init_std n^-1, lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2), weight_decay B^(1/2) D^(-1/2) n
  - only in B: `blocks.0.mixer.f_up.weight` and 2 more: init_std 1, lr B^(1/2) D^(-1/2), eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2)
  - only in B: `blocks.0.mixer.decay_bias` and 2 more: init_std 1, lr B^(1/2) D^(-1/2), eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2)
  - only in B: `blocks.0.mixer.g_proj.weight` and 2 more: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
- Cross-architecture (B at A's proxy base lr): no engine prediction (the engine leaves the O(1) base constants open); measured and reported ("Statistics").

### Width transfer, per variant

| variant | stated | arm | axis | predicted optimum drift | slope interval | mismatched updates | engine factors (unread) |
|---|---|---|---|---|---|---|---|
| dense | 29 | Engine | width | none | [0, 0] |  |  |
| dense |  | SP | width | falls | [-1, 0] | `blocks.0.mixer.wk.weight` 1, `blocks.0.mixer.wo.weight` 1, `blocks.0.mixer.wq.weight` 1, `blocks.0.mixer.wv.weight` 1, `blocks.0.mlp.w1.weight` 1, `blocks.0.mlp.w2.weight` 1, `blocks.0.mlp.w3.weight` 1, `blocks.1.mixer.wk.weight` 1, `blocks.1.mixer.wo.weight` 1, `blocks.1.mixer.wq.weight` 1, `blocks.1.mixer.wv.weight` 1, `blocks.1.mlp.w1.weight` 1, `blocks.1.mlp.w2.weight` 1, `blocks.1.mlp.w3.weight` 1, `blocks.2.mixer.wk.weight` 1, `blocks.2.mixer.wo.weight` 1, `blocks.2.mixer.wq.weight` 1, `blocks.2.mixer.wv.weight` 1, `blocks.2.mlp.w1.weight` 1, `blocks.2.mlp.w2.weight` 1, `blocks.2.mlp.w3.weight` 1, `blocks.3.mixer.wk.weight` 1, `blocks.3.mixer.wo.weight` 1, `blocks.3.mixer.wq.weight` 1, `blocks.3.mixer.wv.weight` 1, `blocks.3.mlp.w1.weight` 1, `blocks.3.mlp.w2.weight` 1, `blocks.3.mlp.w3.weight` 1, `out.weight` 1 |  |
| dense |  | μP | width | none | [0, 0] |  |  |
| gdn | 29 | Engine | width | none | [0, 0] |  |  |
| gdn |  | SP | width | falls | [-1, 0] | `blocks.0.mixer.a_proj.weight` 1, `blocks.0.mixer.b_proj.weight` 1, `blocks.0.mixer.g_proj.weight` 1, `blocks.0.mixer.wk.weight` 1, `blocks.0.mixer.wo.weight` 1, `blocks.0.mixer.wq.weight` 1, `blocks.0.mixer.wv.weight` 1, `blocks.0.mlp.w1.weight` 1, `blocks.0.mlp.w2.weight` 1, `blocks.0.mlp.w3.weight` 1, `blocks.1.mixer.a_proj.weight` 1, `blocks.1.mixer.b_proj.weight` 1, `blocks.1.mixer.g_proj.weight` 1, `blocks.1.mixer.wk.weight` 1, `blocks.1.mixer.wo.weight` 1, `blocks.1.mixer.wq.weight` 1, `blocks.1.mixer.wv.weight` 1, `blocks.1.mlp.w1.weight` 1, `blocks.1.mlp.w2.weight` 1, `blocks.1.mlp.w3.weight` 1, `blocks.2.mixer.a_proj.weight` 1, `blocks.2.mixer.b_proj.weight` 1, `blocks.2.mixer.g_proj.weight` 1, `blocks.2.mixer.wk.weight` 1, `blocks.2.mixer.wo.weight` 1, `blocks.2.mixer.wq.weight` 1, `blocks.2.mixer.wv.weight` 1, `blocks.2.mlp.w1.weight` 1, `blocks.2.mlp.w2.weight` 1, `blocks.2.mlp.w3.weight` 1, `blocks.3.mixer.wk.weight` 1, `blocks.3.mixer.wo.weight` 1, `blocks.3.mixer.wq.weight` 1, `blocks.3.mixer.wv.weight` 1, `blocks.3.mlp.w1.weight` 1, `blocks.3.mlp.w2.weight` 1, `blocks.3.mlp.w3.weight` 1, `out.weight` 1 |  |
| gdn |  | μP | width | none | [0, 0] |  |  |
| kda | 32 | Engine | width | none | [0, 0] |  |  |
| kda |  | SP | width | falls | [-1, 0] | `blocks.0.mixer.b_proj.weight` 1, `blocks.0.mixer.f_down.weight` 1, `blocks.0.mixer.g_proj.weight` 1, `blocks.0.mixer.wk.weight` 1, `blocks.0.mixer.wo.weight` 1, `blocks.0.mixer.wq.weight` 1, `blocks.0.mixer.wv.weight` 1, `blocks.0.mlp.w1.weight` 1, `blocks.0.mlp.w2.weight` 1, `blocks.0.mlp.w3.weight` 1, `blocks.1.mixer.b_proj.weight` 1, `blocks.1.mixer.f_down.weight` 1, `blocks.1.mixer.g_proj.weight` 1, `blocks.1.mixer.wk.weight` 1, `blocks.1.mixer.wo.weight` 1, `blocks.1.mixer.wq.weight` 1, `blocks.1.mixer.wv.weight` 1, `blocks.1.mlp.w1.weight` 1, `blocks.1.mlp.w2.weight` 1, `blocks.1.mlp.w3.weight` 1, `blocks.2.mixer.b_proj.weight` 1, `blocks.2.mixer.f_down.weight` 1, `blocks.2.mixer.g_proj.weight` 1, `blocks.2.mixer.wk.weight` 1, `blocks.2.mixer.wo.weight` 1, `blocks.2.mixer.wq.weight` 1, `blocks.2.mixer.wv.weight` 1, `blocks.2.mlp.w1.weight` 1, `blocks.2.mlp.w2.weight` 1, `blocks.2.mlp.w3.weight` 1, `blocks.3.mixer.wk.weight` 1, `blocks.3.mixer.wo.weight` 1, `blocks.3.mixer.wq.weight` 1, `blocks.3.mixer.wv.weight` 1, `blocks.3.mlp.w1.weight` 1, `blocks.3.mlp.w2.weight` 1, `blocks.3.mlp.w3.weight` 1, `out.weight` 1 |  |
| kda |  | μP | width | none | [0, 0] |  |  |

<!-- /predictions -->

## Compute

`python -m experiments.demos.plan cost --seeds N ...` prints the planned GPU-hours per architecture and phase at N
compared seeds per gated cell (`sweep.config_gpu_hours`'s FLOP model at its assumed MFU, H100 bf16 peak 989 TF/s, 15%
contingency) and their cost at $2 and $1.5 per GPU-hour, before divergences; the EMA's second final evaluation (10·2²⁰
tokens forward, ≈ 2.5% of a run's training FLOPs) is not counted. The smoke phase measures the MFU (`plan mfu`); the
delta mixers' chunked scan runs small matmuls in a Python loop over tiles, so its MFU may fall well below the assumed
one. Running it: `vast/README.md`.

Before extensions, at 40 compared seeds per gated cell (every cell to the last look, as under the null): 641 GPU-h with
contingency, $1,283 at $2 and $962 at $1.5 per GPU-h; at 16 (the cubic law's expectation at half the registered noise):
296 GPU-h, $591 and $443. `python -m experiments.demos.plan cost --seeds 40 16` prints the tables.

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
  dense's optimum; compared seeds run in looks 8 / 16 / 24 / 40 ("Seeds"); every
  verdict reads the EMA weights' loss; predictions and arm (d)'s inputs regenerated for dense → hybrid (no pair fires).
- 2026-11-13, before any run: blinded re-estimation of the compared seeds (registered in 96f2f95) replaced by looks at
  1 / 3 / 6 / 10 twentieths of the level, for the "Seeds" table's power on the divergence laws and the double well; the
  headline, Δ and the cross-architecture cost read the first look's 8 seeds, not a gate-selected count.
- 2026-11-14, before any run (independent review of #241): the looks named for what they are, a weighted Bonferroni
  (not O'Brien–Fleming), and resimulated at 300 draws through the shipped `plan.look`; the rule diff by structural role
  (`roles.role_writes`), not by name; the Engine's predicted drift its own (`predictions.drift`, "none"); a gate fails
  only on the data's `verdicts.NoOptimum`; every verdict reads the loss through `plan.loss`; arm (d)'s block one line per
  pair; the rejected seed options' code removed; a seed-1 block under 3 points is a FAIL decided without the test
  (`verdicts.NoOptimum` in the gate).
- 2026-11-15, awaiting owner confirmation, before any run: gate 2.1's looks keep their cumulative spending (1 / 4 / 10 /
  20 twentieths of each test's level) but take each look's boundaries from the looks' joint law (`sequential`,
  `plan.SCHEDULE`) instead of a weighted Bonferroni: per-look nominal levels, as a fraction of each test's level, from
  0.05 / 0.15 / 0.30 / 0.50 to 0.05 / 0.15–0.16 / 0.33–0.37 / 0.57–0.65 (slope, gap, joint t; "Seeds", Boundaries;
  the sign counts at most one lower); plus a non-binding futility stop once the bounds exclude every drift the
  prediction passes at (`plan.futile`, `plan.PASSING`; its power cost on any alternative at most the excluding bound's
  level spent by look 3; a first version stopping once the bounds excluded drift 0 cost power inside ±τ and was
  replaced on review). Registered constants changed: `plan.SPENDING` (now cumulative), `plan.SCHEDULE`, `plan.PASSING`
  and `plan.futile` new, `plan.share_levels` and `plan.look_levels` removed; gate 2.1's bounds resolved against ±τ and
  0 on both sides. Same level; power +1–6 points at f = 1 at 0.1–0.6 fewer seeds; the futility stop fires in no
  simulated cell, so the null's seeds stay 40 (641 GPU-h).
