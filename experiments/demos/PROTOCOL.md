# Ablation-transfer demos: zero-shot transfer where only an engine-decided factor changes

Pre-registered: written before any GPU run. The "Predictions" block is generated from the engine's derivations
(`python -m experiments.demos.predictions --write`) and committed before the first run; the registered commit is the
one the runs record. Changes after a phase starts go to the change log with their reason; a phase's verdicts are never
edited after it ran. Single source of the plan's numbers: `experiments/demos/plan.py`.

## Questions

Each pair changes one thing in one Llama skeleton. Per pair:

1. **QK-norm on (A) vs off (B)** (`qk` / `noqk`). The registered null control: at fixed head dim the engine is
   expected to change no rule along width. Does every arm's optimum behave the same on A and B?
2. **Gated DeltaNet (A) vs Kimi Delta Attention (B)** (`gdn` / `kda`). GDN's per-head decay gate is a width-to-heads
   projection (heads grow with width); KDA's channel-wise decay passes a fixed rank-64 bottleneck, whose
   down-projection μP treats as an output layer. Does the engine's base lr transfer over width on both, and does each
   baseline drift where its exponents differ from the engine's?
3. **MoE granularity g = 1 (A) vs g = 4 (B)** (`moe1` / `moe4`): N = 8g experts, k = 2g active, expert width
   11d/(8g), so active parameters are fixed. The engine traces g as a scaling axis and its coefficients carry it; SP
   and width-only μP do not. Does A's proxy base lr transfer zero-shot to B?

For every variant and arm: does the base-lr optimum stay fixed as width grows 256 → 2048 (Engine), or drift in the
direction the engine's exponents predict (SP, μP)?

## Model

`experiments/models/llama.py`, shared by every variant: pre-RMSNorm, untied embeddings, no biases, head dim 64,
depth 4, vocabulary 50304, sequence 1024, bf16 autocast with fp32 master weights and optimizer states.

- **Attention**: GQA (kv heads = heads / 4), RoPE, QK-norm a parameter-free per-head RMSNorm (`qk_norm`).
- **Delta mixers** (`DeltaMixer`, GDN and KDA identical but for the decay): q / k / v projections, short causal
  convolutions (4 taps) + SiLU, L2-normalised q / k, a sigmoid write strength per head, the bounded decay
  exp(−5 sigmoid(logit + b)) (Kimi K3 Eq. 5, `docs/papers/kimi_k3.md` §2), the gated delta rule, a head-wise RMSNorm
  and a full-rank sigmoid output gate. GDN: logit from a width → heads projection, one decay per head. KDA: logit
  from width → 64 → heads × 64, one decay per key channel. The bias b is a constant −4 (retention ≈ 0.91 per
  position at init) in every arm. Deviations from the published layers: the same bounded decay map for both (the
  ablation changes only the decay's shape), and no per-head e^A temperature.
- **FFN**: dense SwiGLU (hidden 11d/4), or `RoutedSwiGLU` at g: sigmoid router scores renormalised over the top k,
  no shared expert, no load balancing.
- **Executors.** The engine traces the reference paths (`torch_ops.delta_rule`'s scan; every expert computed, `route`
  selecting). Training runs `fast=True`: `chunked_delta_rule` (16-position tiles, float32 outside autocast) and a
  sparse expert dispatch. Before step 0 every run checks that each fast module's output and parameter gradients equal
  the reference path's in float64 within 1e-10 of their largest entry (`arms.assert_fast_matches_reference`), and
  refuses to start otherwise.

## Data

The release corpus and pipeline (`experiments/release/PROTOCOL.md`, "Data"): FineWeb-Edu `sample-100BT`, GPT-2 BPE,
crc32 split, seeded windows. Every run trains 2²⁸ tokens at batch 256 × 1024 (1024 steps), at every width.

## Arms

The release protocol's three arms (`experiments/release/PROTOCOL.md`, "Arms"; `experiments/release/arms.py`): SP
(N(0, 0.02), clip 1.0), μP (TP5 Table 3, width only, base width 256 = the proxy, clip 1.0) and Engine (`derive_for`
under Adam, MultiplierFree gauge; ratios along width, depth, batch, tokens and, for the routed variants, granularity;
no clipping). AdamW β (0.9, 0.95), ε 1e-8, wd 0.1, 2% warmup then cosine to 10%. Only the base lr is tuned, on the
proxy only; it is the owner's base constant, which the engine leaves open. An engine run refuses to start on any
unresolved issue or undetermined rule.

## Phases

All grids are half-octave. Identity of a run: (variant, arm, width, lr, seed); a run another phase already ran is not
repeated. `python -m experiments.demos.plan jobs PHASE` lists a phase's runs from the finished ones.

| phase | runs |
|---|---|
| smoke | each variant's Engine arm at d2048, 40 steps: measured MFU and peak memory |
| P | proxy d256: 9 points around the arm's release centre (Engine 2⁻⁸, SP / μP 2⁻¹⁰), seeds 1–3 (seed 1's best is the proxy optimum; seeds 2–3 are W2's, run early) |
| Px | seed 1's two points beyond the grid edge where its best is an edge |
| W1 | d512, d1024, d2048: 7 points centred on the proxy optimum (seed 1's best at d256, its zero-shot transfer), seed 1 |
| Wx | as Px at d512–d2048 |
| W2 | every width: gate 2.1's compared seeds 2–17 on seed 1's finite block (`sweep.finite_block`) |
| X | cross-variant: B at A's proxy optimum and at its own, every width, seeds 1–17 (mostly already on B's grid) |

## Statistics

- **Width drift** (per variant and arm): gate 2.1's test, `verdicts.optimum_drift`, unchanged: the OLS slope over
  log₂ width of the argmins of the local interpolants through each width's expected losses, with the compared seeds
  2–17 on seed 1's finite block, a diverged run a missing value (`analyze.curve`). τ = h/(2D) with D = log₂(2048/256)
  = 3 doublings: τ = 1/12 octave per doubling. A prediction "fixed" (the Engine's, and a baseline's "none") passes
  when the slope is shown within ±τ (TOST); "falls" when its upper bound is below 0; "rises" when its lower bound is
  above 0 (the same test on the negated lr axis); "mixed" is reported without a test. Each test is one-sided at 0.05.
- **Cross-variant optimum** (per pair and arm): the same test on two points, A's and B's proxy curves, against the
  pair's log₂ ratio along its axis (granularity: 2; τ = h/4). A structural pair (QK-norm, GDN / KDA) is reported
  without a prediction.
- **Cross-variant cost** (per pair, arm and width): B at A's proxy optimum minus B at its own, paired over seeds
  2–17, `verdicts.interval` (one-sided 0.05 bounds), with its count of diverged pairs. Reported, not a gate.
- A cell whose seed-1 grid diverged everywhere is undetermined (`plan.Diverged`): no later phase runs it.
- **Prediction rule** (the stated reading that turns exponents into drift directions; not a theorem): for an SP / μP
  arm, δ_p is its update entry exponent minus the engine's along the axis, per trained parameter
  (`predictions.drift`). If the engine's coefficients keep the optimum fixed, a global base lr can follow only a
  compromise of the mismatched groups: its slope is read within [−max δ_p, −min δ_p]; "falls" if every nonzero δ_p is
  positive, "rises" if every one is negative, "mixed" otherwise, "none" if all vanish. Init mismatches and the
  engine's derived multipliers (`Derivation.factors`, which the baselines lack) are listed, not read.
- `python -m experiments.demos.analyze --root ROOT` computes every verdict.

Open before the GPU run: gate 2.1's 16 compared seeds were registered for its τ = 0.125, and at τ = 1/12 they are
underpowered. `coupled_optimum.law_count` (drift 0, 200 draws, seed 7; release PROTOCOL "Gate 2.1, size and power"'s
laws at widths 256–2048) needs these compared seeds for 0.95 power, release τ 0.125 → τ 1/12, with the Engine's pass
rate at 16 in parentheses: cubic 21 (0.79) → 39 [37, 49] (0.19); grid edge 23 (0.68) → 30 [29, 37] (0.245); quartic
double well 42 (0.03) → 44 [42, 54] (0.015). Raising the count, or registering τ = 1/8, is the owner's decision before W2.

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
  betas and the trace's sequence `predictions.TRACE_SEQ`; at CPU sizes W_q's and W_k's κ ratios are the same at
  sequences 32 and 64, the embedding's and the norms' move in the third digit). The analysis and the plan read only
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
  premise that κ at init stands for Theorem S's κ (`KAPPA_AT_INIT`). Not reported: the routed-to-shared ratio (no
  shared expert).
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

Not generated yet: run `python -m experiments.demos.architecture_part --write` (it traces every variant at the proxy
config) and commit the result.

<!-- /arm (d) inputs -->

## Predictions

<!-- predictions: generated by `python -m experiments.demos.predictions --write`; do not edit -->

Not generated yet: run `python -m experiments.demos.predictions --write` (cloud; it traces every variant at its
training config) and commit the result before any GPU run.

<!-- /predictions -->

## Compute

`python -m experiments.demos.plan cost` prints the planned GPU-hours per variant and phase (`sweep.config_gpu_hours`'s
FLOP model at its assumed MFU, H100 bf16 peak 989 TF/s, 15% contingency), before extensions and divergences. The
smoke phase measures the MFU (`plan mfu`); the delta mixers' chunked scan runs small matmuls in a Python loop over
tiles, so its MFU may fall well below the assumed one. Running it: `vast/README.md`.

## Change log

- 2026-11-12: registered.
- 2026-11-12, before any run: arm (d) across each pair registered, κ at init from `cross_arch.architecture_part`
  (task 134), on per-group optima of both variants; not run until its preconditions hold.
