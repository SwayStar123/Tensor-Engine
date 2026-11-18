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
3. **GDN hybrid → KDA hybrid** ("GDN → KDA"). The two share every structural role but the decay gate. The GDN hybrid's
   Engine base lr used zero-shot on the KDA hybrid, at every width, against SP and μP tuned on KDA; and, once κ is
   determined, Theorem S's per-group conversion on the matched roles with the decay gate left unconverted (arm (d)).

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
- **Can fail.** The delta mixers' groups are new components: where they fit structure outside dense's function class
  (Theorem I, `docs/research/cross_arch_conversion.md` §3, under its novelty premise, not checked here) no tuning on
  dense predicts their constants; with one global base lr their optimum may sit
  away from dense's. The stage-1 checkpoint reads this from the proxy before the width stages are spent.

## GDN → KDA

The decay logit is the only difference: GDN's per-head scalar `a_proj` (width → heads) against KDA's channel-wise
low-rank `f_down`, `f_up` (width → 64 → heads × 64), each with its bias `decay_bias` (heads, resp. heads × 64). Neither
has the published per-head e^A temperature ("Model"), so the decay gate here is {`a_proj`, `decay_bias`} → {`f_down`,
`f_up`, `decay_bias`}. The engine's role match (generated in "Predictions", from the rule dumps by structural role,
names unread): 22 roles shared with equal rules, `a_proj` only in GDN, `f_down` and `f_up` only in KDA; `decay_bias` is
one role on both sides (its head or channel axis is not a scaling axis).

- **Arms.** The cross arm reads runs the protocol makes anyway: KDA's Engine at GDN's Engine proxy optimum (phase X,
  most of it on KDA's own compared block), against SP and μP tuned on KDA per width (the headline's rule), and its cost
  against KDA's own optimum. Arm (d)'s pair gdn → kda shares both variants' scans and KDA's a with the dense pairs; its
  own runs are b, d0, d1 and the replacements (cost: "Arm (d)").
- **Predictions** (arm (d), generated): every matched group outside U converts by Theorem S's second form,
  c_KDA,h = c*_GDN,g (κ_g/κ_h)(e_h/e_g)^(1/(α̂+1)) with every e_h/e_g = 1 here (no α̂ needed), κ from the engine at init,
  the refused groups listed with the refusal. Today κ is undetermined at every group (the L2 `normalize` of q / k), so no
  group converts. Stated premise, not derived: B's shared-role response operators equal A's up to scale along
  training. Checked at init only (P130's referee, `pro_answers/verify/p130.md`): swapping GDN for KDA moves the shared
  roles' response kernels no more than redrawing GDN's own decay weights; nothing guarantees it during training.
- **The decay gate is unconverted** (`arm_d.unconverted`, kind "changed operand"): every KDA group writing an operand
  that a one-sided role also writes (`architecture_part.changed_operands`). That is `f_down`, `f_up` and `decay_bias`,
  and each delta block's norm, which feeds the decay among other operands. The engine's `architecture_part` matches
  `f_down` and `f_up` to `a_proj` as a factorised map (split ½ each) and `decay_bias` to `decay_bias`; the protocol does
  not use those matches, neither to convert nor for the zero-shot value (b puts them at GDN's global optimum, as
  unmatched groups). Obstructions (P130 §4.3, §5.3, §11.1): **optimizer mismatch** (one source constant cannot set
  two trained factors' rates, and independent per-channel Adam on the biases has no mean conversion; `decay_bias` →
  `decay_bias` is exact only for one shared coordinate) and an **unverified finite-horizon Q**. Not "no finite statistic
  converts": under Q one statistic per role does (P130 §9.3).
- **`arm_d.EMBEDDED` stays empty** (registered). P130 proves GDN embeds in a restricted KDA (`f_up` frozen, the channel
  biases one shared coordinate, tied init) and, with the demo's `f_down` shared across heads, only for heads ≤ head
  dim (width ≤ 4096). The demo's KDA trains `f_up`, has independent channel biases and an untied init (channel
  deviation sd 0.28–0.32 at init), so the embedding does not license its matches.
- **Gated groups.** Every delta-mixer group also stays in U through the output gate (`g_proj`: "gated"), so at most 13
  of KDA's 63 stepped groups can convert (embedding, head, final norm, the down and output projections, the attention
  block's q / k / o). Not because a gate is non-additive: its first-order tangent is additive, and the demo's gate is
  channel-wise, not radial (median |cos| 0.51 with the gated branch; P130 §6.5 and its referee). The premise a gated
  group lacks is a matched optimizer response and Q along training through the gate (**interaction**, unverified).
- **Size evidence, not a prediction.** On a width-64 toy (P130's referee: 300 Adam steps, 3 seeds) full KDA's lr optimum
  sits +0.013 octaves from GDN's, against about 0.25 octaves of seed scatter. One toy; the demo measures its own.
- **Residual tune** ("Arm (d)", (d1)): the decay gate's summed replacement regret decides whether it gets one tuned
  scalar.

## Stage-1 checkpoint (go / no-go)

After P and Px, before W1, for every pair: x = B's own Engine proxy optimum (`plan.own_optimum`: the parabola vertex,
`arm_d.vertex`, of P's seed-mean curve over seeds 1–3; of seed 1's extended curve where that mean's best is an edge)
minus A's transferred proxy optimum (`plan.proxy_optimum`), in octaves.

- **Rule** (`plan.checkpoint`, registered): **no-go** if |x| > h/2 = ¼ octave, else go. Under the quadratic loss in log₂
  lr the zero-shot point's excess over B's own optimum is κx²/2, inside Δ = κh²/8 exactly when |x| ≤ h/2. Go is
  necessary, not sufficient: the headline's Δ uses κ's lower bound (a narrower band), reads every width, and compares
  with the tuned baseline, for which B's Engine at its own optimum stands in here (stated). x carries the proxy seeds'
  noise; no interval is attached.
- **On a no-go** the pair's zero-shot headline is reported as expected **fail** (not shown), before any width stage is
  spent, and the owner decides whether to run W1 onwards. `python -m experiments.demos.plan checkpoint --root ROOT`
  prints each pair's x and verdict and exits 1 unless every pair goes (a no-go, an undetermined optimum or a pending
  run), which stops the vast loop before W1 (`vast/README.md`). The width stages
  also answer question 2, which does not depend on the checkpoint.
- New components make a no-go a real possibility for dense → hybrid (see "What transfers"). A no-go is a result, reported;
  the zero-shot arm still runs if the owner continues, and its verdict is the one read.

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
| (checkpoint) | a command, not a phase, no runs: stage 1's go / no-go per pair ("Stage-1 checkpoint"); a no-go stops the loop for the owner's decision |
| X | per pair (`plan.PAIRS`: dense → each hybrid, GDN → KDA), B's Engine at A's Engine proxy optimum (the cross-architecture zero-shot), every width, the first look's 8 compared seeds (`plan.fixed_seeds`; mostly already on B's grid) |
| D | arm (d) ("Arm (d)"), only for pairs its frozen export lets fire (none today) |

## Seeds

Gate 2.1's test and τ are unchanged; its level is spent over looks. The calibration laws assume a noise-to-curvature
ratio r = σ/(κh²) (0.3 on the cubic family: sd 0.3, κh² = 1, before the per-seed tilt); at that noise the fixed 40 seeds
reach 0.87–0.97 power (generated block; `python -m experiments.demos.power` prints the seeds each law needs). `python -m
experiments.demos.seed_design run` simulates the Engine's TOST through the shipped path (`power.fixed`,
`power.sequential`: `plan`'s runs and extensions, `plan.width_gate`, `plan.look`), each law's noise sd and tilt scaled
by f (f = 1: the registered laws); the +τ and −τ draws are independent. The size is the pass rate among the ±τ draws
whose estimand on the blocks the runs choose is in the null (|θ| ≥ τ); on the double well some ±τ draws' estimand lies
inside ±τ, so its unconditional pass rate is higher. SP's one-sided null under the looks is not simulated.
`seed_designs.json` holds the results and the hashes of the code and predictions they come from;
`test_seed_designs_block_is_current` checks both the block and the hashes, so a change to the gate, the plan or the laws
makes them stale.

<!-- seed designs: generated by `python -m experiments.demos.seed_design run`; do not edit -->

300 draws per law and drift, seed 7. Per law: power at drift 0 / mean compared seeds there, at f = 0.5 and f = 1; at drift ±τ (f = 1), the size among draws whose estimand is in the null [its 95% upper bound] (unconditional pass rate; draws decided without the test, left out of the size) / mean seeds.

| design | cubic | edge | quartic | mnar | diverge |
|---|---|---|---|---|---|
| fixed | 1.00 / 40.0 ; 0.95 / 40.0 ; 0.000 [0.005] (0.000; 0) / 40.0 | 1.00 / 40.0 ; 0.97 / 40.0 ; 0.002 [0.008] (0.002; 0) / 40.0 | 1.00 / 40.0 ; 0.89 / 40.0 ; 0.000 [0.006] (0.102; 0) / 40.0 | 1.00 / 40.0 ; 0.95 / 40.0 ; 0.000 [0.005] (0.000; 0) / 40.0 | 0.93 / 40.0 ; 0.87 / 40.0 ; 0.000 [0.005] (0.000; 0) / 40.0 |
| registered | 1.00 / 16.4 ; 0.92 / 35.4 ; 0.000 [0.005] (0.000; 0) / 40.0 | 1.00 / 16.2 ; 0.93 / 35.1 ; 0.000 [0.005] (0.000; 0) / 40.0 | 1.00 / 17.6 ; 0.80 / 38.8 ; 0.000 [0.006] (0.085; 0) / 39.8 | 1.00 / 21.4 ; 0.92 / 35.8 ; 0.000 [0.005] (0.000; 0) / 40.0 | 0.89 / 28.9 ; 0.79 / 37.5 ; 0.000 [0.005] (0.000; 0) / 40.0 |
| equal | 1.00 / 15.6 ; 0.87 / 36.1 ; 0.000 [0.005] (0.000; 0) / 40.0 | 1.00 / 15.2 ; 0.87 / 35.8 ; 0.000 [0.005] (0.000; 0) / 40.0 | 1.00 / 17.0 ; 0.71 / 39.0 ; 0.000 [0.006] (0.070; 0) / 39.8 | 1.00 / 20.8 ; 0.87 / 36.5 ; 0.000 [0.005] (0.000; 0) / 40.0 | 0.89 / 28.4 ; 0.74 / 37.9 ; 0.000 [0.005] (0.000; 0) / 40.0 |

Ranges over the laws:

- fixed: power 0.87–0.97 at f = 1, 0.93–1.00 at f = 0.5; seeds 40.0–40.0 / 40.0–40.0; size ≤ 0.002 [bound ≤ 0.008]
- registered: power 0.79–0.93 at f = 1, 0.89–1.00 at f = 0.5; seeds 35.1–38.8 / 16.2–28.9; size ≤ 0.000 [bound ≤ 0.006]
- equal: power 0.71–0.87 at f = 1, 0.89–1.00 at f = 0.5; seeds 35.8–39.0 / 15.2–28.4; size ≤ 0.000 [bound ≤ 0.006]

<!-- /seed designs -->

| option | seeds | size | outcome |
|---|---|---|---|
| fixed 40 | 40 | generated block | the baseline |
| (a) per-seed interpolant optima, t on their slopes | 15–31 at f = 1 | 0.74 on the double well | rejected: a per-seed argmin's mean is not the estimand (findings 2026-11-07) |
| (a) one parabola per width, delta-method t on the vertex slope | > 64 (cubic) or 2–3 | 1.00 on the double well | rejected: the vertex's shape bias |
| (b) blinded re-estimation from seeds 1–3 | E 15 / 36 at f = 0.5 / 1 | ≤ 0.005 (level by construction) | rejected: power 0.55 / 0.65 / 0.08 on the divergence laws and the double well at f = 0.5 |
| (c) looks at equal shares | generated block | generated block | rejected: less power than the registered spending's on every law at f = 1 |
| **(c) looks at 1 / 3 / 6 / 10 twentieths** | generated block | generated block | **registered** |

(a) and (b) were simulated at 100 and 200 draws by code removed after the decision (`seed_design.py` at 510ace7).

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
- **Cross-architecture headline** (`analyze.headline`; per source A, architecture B, baseline and width; dense on
  itself above the proxy, each `plan.PAIRS` pair at every width): B's Engine zero-shot from A (B's engine rules at A's
  Engine proxy optimum) minus the baseline tuned on B at that width (the best seed-mean point of its compared block,
  chosen on the same seeds, which favours it), paired over the first look's 8 compared seeds (μP's 3;
  `plan.fixed_seeds`: fixed before any data, so no gate's stopping selects them). Verdict, one-sided at 0.05
  (`verdicts.non_inferior`): "superior" (shown below 0), "non-inferior" (shown below Δ) or "not shown"; Δ = κ_lcb h²/8,
  the release's rule (`plan.margin`: the curvature's 0.95 lower bound from B's Engine on those seeds at
  the proxy anchor; none without a positive bound). Δ's own bound holds at 0.05, so the level is ≤ 0.10. SP is gated;
  μP descriptive.
- **Cross-architecture cost** (`analyze.cross_costs`; per pair and width): B's Engine at A's proxy optimum minus at
  its own, paired over the same 8 seeds (`verdicts.interval`), with its diverged count, and the octaves from A's optimum
  to B's own. Reported, not a gate.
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
no pair can: κ is undetermined at every hybrid group (the delta mixers' L2 `normalize` has no first-step rule).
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
- **U** (`arm_d.unconverted`), each stepped B group once, with its obstruction code (P130 §11): the unmatched (new
  component); the changed operand (a group reaching a write, output or input path that a role only one side has also
  reaches, `architecture_part.changed_operands`: optimizer mismatch; unless the pair is in `arm_d.EMBEDDED`, pairs
  with a proved training embedding: none); the gated (non-empty gates: interaction); each also an unverified
  finite-horizon Q; and the matched ones with κ_g or κ_h undetermined. No taring. Status (P130's three): converted
  (exact), converted given one statistic, undetermined from source; every group of U is the last. The residual groups
  (`arm_d.residual`): the unmatched, and the changed-operand groups none of whose paths is unchanged (an upstream norm
  feeding the changed operand among others stays in U, untuned).
- **Runs on B** (phase D, `plan.arm_d_plan`; seeds `plan.ARM_D_SEEDS` = 2–4): a = B at c*_B,h; b = B zero-shot at A's
  proxy optimum, a matched group at c*_A,g of its one match (several matches: refused), an unmatched one at c*_A;
  d0 = the conversion, U at its b value; d1 = d0 times one global scalar re-tuned on B (a `plan.ARM_D_GRID`-point
  half-octave grid around 1 at seed 1, then the seeds at its best); per stepped group h, a replacement run (a but h at
  its b value), reg_h(b) = R − a. R = proxy val loss. Then the residual tune (below). A run is named by a digest of its base lr and group multipliers,
  so a point several steps ask for runs once. `python -m experiments.demos.plan jobs D` lists the next step's runs from
  the finished ones (each scan step waits for the one before); rerun it until it lists none.
- **Rules** (`arm_d.verdict`). The release's: per seed I_b = (b − a) − Σ_h reg_h(b), S = Σ_{h∈U} reg_h(b), D = d0 − a;
  void if |I_b| > 2 SE(I_b), else pass if |D − S| ≤ 2 SE(D − S), else fail. Secondary, H = ½(b − a): substantial,
  inconclusive or insufficient as D − H is below −2 SE, within ±2 SE, or above 2 SE. Each SE is the per-seed values'
  sd over √3 (2 df); a diverged run makes the verdict undetermined. Reported: D1 = d1 − a, and per converted group
  log₂(c_B,h / c*_B,h) (the release's spectral-shape signature). Prediction: pass, under the additive premise, the
  premise that κ at init stands for Theorem S's κ (`KAPPA_AT_INIT`), and the premise that B's matched roles' response
  operators equal A's up to scale along training (stated; at most checked at init).
- **Residual tune, (d1) of the residual groups** (`plan.residual_tuned`, registered). Once a and the replacements are
  in: if residual groups exist and their summed replacement regret Σ_h reg_h(b), mean over the seeds, exceeds B's
  non-inferiority margin Δ (`plan.margin`, the headline's), or B has no Δ, their one common lr scalar is tuned on B: a
  1-D scan of 2^m on all of them at once on top of d0 (m ∈ `plan.ARM_D_SCAN`, edge extensions as the per-group scans,
  seed 1, vertex fit), then the seeds at the fit (`plan.ARM_D_SEEDS`). Reported as R = residual − a with the
  multiplier: an **explicitly tuned residual**, never a transferred constant, and not read by the pass / fail rule
  (a diverged or unbracketed residual scan leaves the verdict standing, the residual undetermined). Limits, stated:
  the trigger is a 3-seed point estimate, and the sum of one-at-a-time regrets omits the groups' cross terms; a
  non-finite sum tunes.
  On GDN → KDA these are the decay gate (`f_down`, `f_up`, `decay_bias` of each delta block); on dense → hybrid, the
  delta mixers' unmatched groups. Cost: 5 + 3 runs per pair with residual groups, counted. Δ reads B's Engine at the
  proxy on the first look's seeds (W2), so D waits for those runs.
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
  stepped group on A and B, and on B (stepped groups + 4) × 3 + 7 more, and the residual tune's 5 + 3 where B has
  residual groups; each pair less what an earlier pair runs (a variant's scans and a are the same in every pair, so
  GDN → KDA adds only B's b, d0, d1, replacements and residual tune, if the dense pairs fire too; the block also gives
each pair's cost alone); the wall-clock on `plan.ARM_D_GPUS` GPUs, each
  scan step after the one before (A and B side by side), then B's runs, then d1's best and the residual tune. Per pair
  below; the groups, matches, changed operands and κ are in `arm_d_inputs.json`.

<!-- arm (d) inputs: generated by `python -m experiments.demos.architecture_part --write`; do not edit -->

- **dense → gdn**: cannot fire: no group is converted (gated 12, unmatched 41, κ undetermined 7; first-step constants refused: first-step coefficients of normalize: an L2 norm). Runs 702, 10.6 GPU-h before extensions beyond the earlier pairs' (702, 10.6 GPU-h alone).
- **dense → kda**: cannot fire: no group is converted (gated 12, unmatched 44, κ undetermined 7; first-step constants refused: first-step coefficients of normalize: an L2 norm). Runs 531, 8.1 GPU-h before extensions beyond the earlier pairs' (726, 11.0 GPU-h alone).
- **gdn → kda**: cannot fire: no group is converted (changed operand 12, gated 38, κ undetermined 13; first-step constants refused: first-step coefficients of normalize: an L2 norm). Runs 213, 3.2 GPU-h before extensions beyond the earlier pairs' (831, 12.6 GPU-h alone).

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

| dense groups | dense mixer | gdn groups | gdn mixer | rules |
|---|---|---|---|---|
| `tok.weight` | - | `tok.weight` | - | equal |
| `blocks.0.attn_norm.weight` +3 | attention | `blocks.3.attn_norm.weight` | attention | equal |
| `blocks.0.mixer.wq.weight` +3 | attention | `blocks.3.mixer.wq.weight` | attention | equal |
| `blocks.0.mixer.wk.weight` +3 | attention | `blocks.3.mixer.wk.weight` | attention | equal |
| `blocks.0.mixer.wv.weight` +3 | attention | `blocks.3.mixer.wv.weight` | attention | equal |
| `blocks.0.mixer.wo.weight` +3 | attention | `blocks.3.mixer.wo.weight` | attention | equal |
| `blocks.0.mlp_norm.weight` +3 | attention | `blocks.0.mlp_norm.weight` +3 | attention, gdn | equal |
| `blocks.0.mlp.w1.weight` +3 | attention | `blocks.0.mlp.w1.weight` +3 | attention, gdn | equal |
| `blocks.0.mlp.w3.weight` +3 | attention | `blocks.0.mlp.w3.weight` +3 | attention, gdn | equal |
| `blocks.0.mlp.w2.weight` +3 | attention | `blocks.0.mixer.wo.weight` +6 | attention, gdn | equal |
| `norm.weight` | - | `norm.weight` | - | equal |
| `out.weight` | - | `out.weight` | - | equal |
| - | - | `blocks.0.attn_norm.weight` +2 | gdn | only B |
| - | - | `blocks.0.mixer.wq.weight` +2 | gdn | only B |
| - | - | `blocks.0.mixer.q_conv` +2 | gdn | only B |
| - | - | `blocks.0.mixer.wk.weight` +2 | gdn | only B |
| - | - | `blocks.0.mixer.k_conv` +2 | gdn | only B |
| - | - | `blocks.0.mixer.wv.weight` +2 | gdn | only B |
| - | - | `blocks.0.mixer.v_conv` +2 | gdn | only B |
| - | - | `blocks.0.mixer.b_proj.weight` +2 | gdn | only B |
| - | - | `blocks.0.mixer.a_proj.weight` +2 | gdn | only B |
| - | - | `blocks.0.mixer.decay_bias` +2 | gdn | only B |
| - | - | `blocks.0.mixer.g_proj.weight` +2 | gdn | only B |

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

| dense groups | dense mixer | kda groups | kda mixer | rules |
|---|---|---|---|---|
| `tok.weight` | - | `tok.weight` | - | equal |
| `blocks.0.attn_norm.weight` +3 | attention | `blocks.3.attn_norm.weight` | attention | equal |
| `blocks.0.mixer.wq.weight` +3 | attention | `blocks.3.mixer.wq.weight` | attention | equal |
| `blocks.0.mixer.wk.weight` +3 | attention | `blocks.3.mixer.wk.weight` | attention | equal |
| `blocks.0.mixer.wv.weight` +3 | attention | `blocks.3.mixer.wv.weight` | attention | equal |
| `blocks.0.mixer.wo.weight` +3 | attention | `blocks.3.mixer.wo.weight` | attention | equal |
| `blocks.0.mlp_norm.weight` +3 | attention | `blocks.0.mlp_norm.weight` +3 | attention, kda | equal |
| `blocks.0.mlp.w1.weight` +3 | attention | `blocks.0.mlp.w1.weight` +3 | attention, kda | equal |
| `blocks.0.mlp.w3.weight` +3 | attention | `blocks.0.mlp.w3.weight` +3 | attention, kda | equal |
| `blocks.0.mlp.w2.weight` +3 | attention | `blocks.0.mixer.wo.weight` +6 | attention, kda | equal |
| `norm.weight` | - | `norm.weight` | - | equal |
| `out.weight` | - | `out.weight` | - | equal |
| - | - | `blocks.0.attn_norm.weight` +2 | kda | only B |
| - | - | `blocks.0.mixer.wq.weight` +2 | kda | only B |
| - | - | `blocks.0.mixer.q_conv` +2 | kda | only B |
| - | - | `blocks.0.mixer.wk.weight` +2 | kda | only B |
| - | - | `blocks.0.mixer.k_conv` +2 | kda | only B |
| - | - | `blocks.0.mixer.wv.weight` +2 | kda | only B |
| - | - | `blocks.0.mixer.v_conv` +2 | kda | only B |
| - | - | `blocks.0.mixer.b_proj.weight` +2 | kda | only B |
| - | - | `blocks.0.mixer.f_down.weight` +2 | kda | only B |
| - | - | `blocks.0.mixer.f_up.weight` +2 | kda | only B |
| - | - | `blocks.0.mixer.decay_bias` +2 | kda | only B |
| - | - | `blocks.0.mixer.g_proj.weight` +2 | kda | only B |

- Cross-architecture (B at A's proxy base lr): no engine prediction (the engine leaves the O(1) base constants open); measured and reported ("Statistics").

### gdn_kda: gdn (A) → kda (B)

- Engine rule diff by structural role (`roles.role_writes`, names unread): 0 of 22 roles both have differ (57 groups of A, 57 of B); roles only in A: 1, only in B: 2 (6 groups).
  - only in A: `blocks.0.mixer.a_proj.weight` and 2 more: init_std n^(-1/2), lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2) n
  - only in B: `blocks.0.mixer.f_down.weight` and 2 more: init_std n^-1, lr B^(1/2) D^(-1/2) n^-1, eps B^(-1/2), weight_decay B^(1/2) D^(-1/2) n
  - only in B: `blocks.0.mixer.f_up.weight` and 2 more: init_std 1, lr B^(1/2) D^(-1/2), eps B^(-1/2) n^-1, weight_decay B^(1/2) D^(-1/2)

| gdn groups | gdn mixer | kda groups | kda mixer | rules |
|---|---|---|---|---|
| `tok.weight` | - | `tok.weight` | - | equal |
| `blocks.0.attn_norm.weight` +2 | gdn | `blocks.0.attn_norm.weight` +2 | kda | equal |
| `blocks.0.mixer.wq.weight` +2 | gdn | `blocks.0.mixer.wq.weight` +2 | kda | equal |
| `blocks.0.mixer.q_conv` +2 | gdn | `blocks.0.mixer.q_conv` +2 | kda | equal |
| `blocks.0.mixer.wk.weight` +2 | gdn | `blocks.0.mixer.wk.weight` +2 | kda | equal |
| `blocks.0.mixer.k_conv` +2 | gdn | `blocks.0.mixer.k_conv` +2 | kda | equal |
| `blocks.0.mixer.wv.weight` +2 | gdn | `blocks.0.mixer.wv.weight` +2 | kda | equal |
| `blocks.0.mixer.v_conv` +2 | gdn | `blocks.0.mixer.v_conv` +2 | kda | equal |
| `blocks.0.mixer.b_proj.weight` +2 | gdn | `blocks.0.mixer.b_proj.weight` +2 | kda | equal |
| `blocks.0.mixer.decay_bias` +2 | gdn | `blocks.0.mixer.decay_bias` +2 | kda | equal |
| `blocks.0.mixer.g_proj.weight` +2 | gdn | `blocks.0.mixer.g_proj.weight` +2 | kda | equal |
| `blocks.0.mixer.wo.weight` +6 | attention, gdn | `blocks.0.mixer.wo.weight` +6 | attention, kda | equal |
| `blocks.0.mlp_norm.weight` +3 | attention, gdn | `blocks.0.mlp_norm.weight` +3 | attention, kda | equal |
| `blocks.0.mlp.w1.weight` +3 | attention, gdn | `blocks.0.mlp.w1.weight` +3 | attention, kda | equal |
| `blocks.0.mlp.w3.weight` +3 | attention, gdn | `blocks.0.mlp.w3.weight` +3 | attention, kda | equal |
| `blocks.3.attn_norm.weight` | attention | `blocks.3.attn_norm.weight` | attention | equal |
| `blocks.3.mixer.wq.weight` | attention | `blocks.3.mixer.wq.weight` | attention | equal |
| `blocks.3.mixer.wk.weight` | attention | `blocks.3.mixer.wk.weight` | attention | equal |
| `blocks.3.mixer.wv.weight` | attention | `blocks.3.mixer.wv.weight` | attention | equal |
| `blocks.3.mixer.wo.weight` | attention | `blocks.3.mixer.wo.weight` | attention | equal |
| `norm.weight` | - | `norm.weight` | - | equal |
| `out.weight` | - | `out.weight` | - | equal |
| `blocks.0.mixer.a_proj.weight` +2 | gdn | - | - | only A |
| - | - | `blocks.0.mixer.f_down.weight` +2 | kda | only B |
| - | - | `blocks.0.mixer.f_up.weight` +2 | kda | only B |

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

Before extensions, at 40 compared seeds per gated cell (every cell to the last look, as under the null): 644 GPU-h with
contingency, $1,288 at $2 and $966 at $1.5 per GPU-h; at 16 (the cubic law's expectation at half the registered noise):
298 GPU-h, $597 and $447. GDN → KDA's X runs add at most 3 GPU-h (fewer where GDN's optimum lies on KDA's compared
block, which W2 runs anyway); arm (d), counted only where a pair fires (none today), is in its generated block. `python -m experiments.demos.plan cost --seeds 40 16` prints the tables.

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
- 2026-11-18, before any run: the GDN → KDA pair (zero-shot in X, the headline and the cost; arm (d) with the decay
  gate as changed operands, unconverted, and the P130 hook `arm_d.EMBEDDED`); the residual tune of the residual groups
  when their summed regret exceeds Δ; the stage-1 go / no-go checkpoint (|x| > h/2); arm (d)'s cost net of runs shared
  across pairs; predictions and arm (d)'s inputs regenerated (no pair fires).
- 2026-11-18, before any run (P130 and its referee): `arm_d.EMBEDDED` kept empty for GDN → KDA (the demo's KDA breaks
  the training embedding); U's reasons are P130's obstruction codes (optimizer mismatch, interaction, new component,
  unverified finite-horizon Q), not Theorem I or a non-additive gate; the matched roles' conversion rests on a stated
  response-operator premise; "Theorem I's groups" renamed the residual groups.
