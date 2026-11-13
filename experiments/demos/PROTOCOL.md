# Ablation-transfer demos: zero-shot transfer where only an engine-decided factor changes

Pre-registered: written before any GPU run. The "Predictions" block and `predictions.json` are generated from the
engine's derivations (`python -m experiments.demos.predictions --write`) and committed before the first run; the
registered commit is the one the runs record. Every GPU launch's rank 0 refuses to start any training unless
`predictions.json` is committed unmodified and equals a regeneration from the committed code at the training sequence
(`predictions.registered`), and logs its SHA-256 (`vast.run`, ROOT/launches.jsonl). Changes after a phase starts go to the change log with their reason; a phase's verdicts are never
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
depth 4, vocabulary 50304, sequence 1024, bf16 autocast with fp32 master weights and optimizer states. Depth is fixed
at 4 and not traced: the engine scales along width (and granularity) only, and depth's constants are absorbed by the
tuned base lr, which every width receives zero-shot at the same depth.

- **Attention**: GQA (kv heads = heads / 4), RoPE, QK-norm a parameter-free per-head RMSNorm (`qk_norm`).
- **Delta mixers** (`DeltaMixer`, GDN and KDA identical but for the decay): q / k / v projections, short causal
  convolutions (4 taps) + SiLU, L2-normalised q / k, a sigmoid write strength per head, the bounded decay
  exp(−5 sigmoid(logit + b)) (Kimi K3 Eq. 5, `docs/papers/kimi_k3.md` §2), the gated delta rule, a head-wise RMSNorm
  and a full-rank sigmoid output gate. The head-wise output RMSNorm's eps is a fixed 1e-6 (`llama.OUTPUT_NORM_EPS`),
not the dtype's. GDN: logit from a width → heads projection, one decay per head. KDA: logit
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
crc32 split, seeded windows. Every run trains 2²⁷ tokens at batch 256 × 1024 (512 steps), at every width.

## Arms

The release protocol's three arms (`experiments/release/PROTOCOL.md`, "Arms"; `experiments/release/arms.py`): SP
(N(0, 0.02), clip 1.0), μP (TP5 Table 3, width only, base width 256 = the proxy, clip 1.0) and Engine (`derive_for`
under Adam, MultiplierFree gauge; ratios along width, batch, tokens and, for the routed variants, granularity;
no clipping). AdamW β (0.9, 0.95), ε 1e-8, wd 0.1, 2% warmup then cosine to 10%. Only the base lr is tuned, on the
proxy only; it is the owner's base constant, which the engine leaves open. An engine run refuses to start on any
unresolved issue or undetermined rule.

## Phases

All grids are half-octave. Identity of a run: (variant, arm, width, lr, seed); a run another phase already ran is not
repeated; μP at its base width (the proxy) is SP, run for run (`plan.run_arm`), so its proxy runs are SP's. A variant
the registered predictions mark refused has no runs (`plan.cells`). `python -m experiments.demos.plan jobs PHASE` lists
a phase's runs from the finished ones. Compared seeds (`plan.compared`): 2–41 on the Engine and SP arms
(`plan.COMPARED_SEEDS` = 40), 2–4 on μP (`plan.MUP_SEEDS` = 3).

| phase | runs |
|---|---|
| smoke | each variant's Engine arm at d2048, 40 steps: measured MFU and peak memory |
| P | proxy d256: 9 points around the arm's release centre (Engine 2⁻⁸, SP / μP 2⁻¹⁰), seeds 1–3 (seed 1's best is the proxy optimum; seeds 2–3 are W2's, run early) |
| Px | seed 1's two points beyond the edge of its curve where its best is that edge, repeated until bracketed, at most `plan.EXTENSION_ROUNDS` = 3 times (then the optimum is beyond the grid, `plan.BeyondGrid`) |
| W1 | d512, d1024, d2048: 7 points centred on the proxy optimum (seed 1's best at d256, its zero-shot transfer), seed 1 |
| Wx | as Px at d512–d2048 |
| W2 | every width whose optimum is bracketed: the arm's compared seeds on seed 1's finite block (`sweep.finite_block`) |
| X | cross-variant: B at A's proxy optimum and at its own, every width, the arm's compared seeds (mostly already on B's grid) |

## Statistics

- **Width drift** (per variant and arm): gate 2.1's test, `verdicts.optimum_drift`, unchanged: the OLS slope over
  log₂ width of the argmins of the local interpolants through each width's expected losses, with the compared seeds
  on seed 1's finite block, a diverged run a missing value (`analyze.curve`). τ = h/(2D) with D = log₂(2048/256)
  = 3 doublings: τ = 1/12 octave per doubling. A prediction "fixed" (the Engine's, and a baseline's "none") passes
  when the slope is shown within ±τ (TOST); "falls" when its upper bound is below 0; "rises" when its lower bound is
  above 0 (the same test on the negated lr axis); "mixed" is reported without a test. Each test is one-sided at 0.05.
  Gated on the Engine and SP arms; μP's 3 seeds make its slope and bounds descriptive. A width whose optimum lies
  beyond its extended grid decides without the test: "beyond grid, consistent" where the prediction drifts that way
  (falls: below; rises: above), else FAIL.
- **Headline** (per variant, baseline and width above the proxy): the Engine's zero-shot loss (at its proxy optimum)
  minus the baseline's tuned at that width (the best seed-mean point of its compared block), paired over the common
  compared seeds, `verdicts.interval`. The baseline's best is chosen on the same seeds, which favours it. Reported.
- **Cross-variant optimum** (per pair and arm): the same test on two points, A's and B's proxy curves, against the
  pair's log₂ ratio along its axis (granularity: 2; τ = h/4). A structural pair (QK-norm, GDN / KDA) is reported
  without a prediction.
- **Cross-variant cost** (per pair, arm and width): B at A's proxy optimum minus B at its own, paired over the arm's
  compared seeds, `verdicts.interval` (one-sided 0.05 bounds), with its count of diverged pairs. Reported, not a gate.
- A cell whose seed-1 grid diverged everywhere, or whose proxy optimum lies beyond its extended grid, is undetermined
  (`plan.Diverged`, `plan.BeyondGrid`): no later phase runs it.
- **Prediction rule** (the stated reading that turns exponents into drift directions; not a theorem): for an SP / μP
  arm, δ_p is its update entry exponent minus the engine's along the axis, per trained parameter
  (`predictions.drift`). If the engine's coefficients keep the optimum fixed, a global base lr can follow only a
  compromise of the mismatched groups: its slope is read within [−max δ_p, −min δ_p]; "falls" if every nonzero δ_p is
  positive, "rises" if every one is negative, "mixed" otherwise, "none" if all vanish. Init mismatches and the
  engine's derived multipliers (`Derivation.factors`, which the baselines lack) are listed, not read.
- `python -m experiments.demos.analyze --root ROOT` computes every verdict.

**Budget** (the owner's decision, 2026-11-13): TOKENS = 2²⁷, 40 compared seeds on the Engine and SP arms, 3 on μP
(descriptive, not gated), τ = 1/12. Gate 2.1's power at this design (`python -m experiments.demos.power`, the demos'
grids and centres at τ = 1/12):

POWER_TABLE

## Arm (d): theory-converted constants across a pair (d-init)

The release's arm (d) (`experiments/release/PROTOCOL.md`; `docs/research/cross_arch_conversion.md` §6, Theorem S's
second form) on each `plan.PAIRS` pair, A → B, Engine arm, at the proxy, with κ at init from the engine (d-init) in
place of a measured κ. Registered, not run: a pair runs only once its preconditions hold.

**Why per-group optima.** The rule S = D rests on a and on A's constants being per-group optima. With the demo's one
global base lr on both sides, additive (Q) gives D − S = Σ_h [q_h(c*_A κ_g/κ_h) − q_h(c_a)] over the matched non-gated h
(q_h: h's risk term, c_a: B's global optimum). That is not 0 unless every κ_g/κ_h is equal, so a conversion that beats a
would read "fail". The arm therefore tunes each group on both variants first, as the release does per role.

- **Per-group optima.** On A and on B, from the variant's Engine proxy optimum c* (`plan.proxy_optimum`): one coordinate
  pass over the stepped groups in graph order, each group's lr times 2^m, m ∈ `plan.ARM_D_SCAN` (−2…2), seed 1, plus two
  points beyond the edge where the best is an edge (as phase Px), the groups already scanned held at their fitted
  optima. A fitted optimum is the parabola's vertex over the best point ± 1, unrounded (the release rounds to
  half-octaves; here a, b and d0 all run at unrounded values, so rounding adds no second-order term). This gives c*_A,g
  and c*_B,h.
- **Inputs.** The match, κ_g and κ_h, e_h/e_g, shares and gates: `python -m experiments.demos.architecture_part`
  (`cross_arch.architecture_part` on both variants' engine-arm traces at the proxy config, first step at B's batch,
  sequence and betas; its stated assumptions are listed). A variant whose engine arm refuses has every κ undetermined.
  Nothing measured.
- **α̂.** The demo trains one horizon (2²⁸ tokens), so it has none. α̂ enters only through (e_h/e_g)^(1/(α̂+1)), where a
  matched group's ratio ≠ 1. In the registered pairs every ratio is 1 (the routed groups' k/N = 1/4 at every g), so none
  is needed. A pair with a ratio ≠ 1 needs A's per-group optima at a second horizon (c*_T ∝ T^(−α/(α+1))), which the
  plan does not run.
- **Conversion.** A matched group h of B (match g) gets c_B,h = c*_A,g (κ_g/κ_h) (e_h/e_g)^(1/(α̂+1)); a factorised
  match, its share of the sum, as the export states (`FACTORISED_RATE_SPLIT`).
- **U**, each group once: the unmatched B groups, the gated ones (non-empty gates), and the matched ones with κ_g or κ_h
  undetermined. No taring.
- **Runs on B** (seeds `plan.ARM_D_SEEDS`, 2–4): a = B at c*_B,h; b = B zero-shot, a matched group at c*_A,g, an
  unmatched one at c*_A; d0 = the conversion, U at its b value (S = D needs d0 and b equal on U); d1 = d0 times one
  global scalar re-tuned on B (a `plan.ARM_D_GRID`-point half-octave grid around 1 at seed 1, then seeds 2–4 at its
  best); per stepped group h, a replacement run (a but h at its b value), reg_h(b) = R − a. R = proxy val loss.
- **Rules.** The release's: I_b = (b − a) − Σ_h reg_h(b), S = Σ_{h∈U} reg_h(b), D = d0 − a; void if |I_b| > 2 SE(I_b),
  else pass if |D − S| ≤ 2 SE(D − S), else fail. Secondary, H = ½(b − a): substantial, inconclusive or insufficient
  as D − H is below −2 SE, within ±2 SE, or above 2 SE. SEs pooled from the seed scatter over seeds 2–4. Reported: per
  converted group, log₂(c_B,h / c*_B,h) (the release's spectral-shape signature). Prediction: pass, under the additive
  premise and the premise that κ at init stands for Theorem S's κ (`KAPPA_AT_INIT`). Not reported: the routed-to-shared
  ratio (no shared expert).
- **Deviations from the release arm.** Groups, not roles; per-group scans on both sides, not role scans on the source
  only; κ at init from the engine, not measured; U at its zero-shot value, not the gauge default; unmatched groups'
  zero-shot value A's global optimum.
- **Preconditions** per pair: both variants' engine arms run; a matched non-gated group has κ_g ≠ κ_h, both determined
  (else d0 = b on every group the arm converts); and a per-group lr multiplier in the run config (`RunConfig.role_lr`
  scales roles, not groups), which is not built.
- **Cost** (`architecture_part.arm_runs`, `sweep.config_gpu_hours` at the proxy config): 5 scan runs per stepped group
  on A and B (before edge extensions), and on B (stepped groups + 4) × 3 + 7 more. qk_norm 60 + 115 runs, 5.3 GPU-h;
  decay 95 + 179, 8.3; granularity 65 + 123, 5.7; 19.3 GPU-h in all, 22.2 with 15% contingency, against the plan's 1551.
- **Status** (the export at CPU sizes, `tests/test_demos_dryrun.py`): qk_norm matches every group at its exact key with
  κ determined. decay: κ refused (first at the L2 normalisation of q and k). granularity: both engine arms refuse (task
  132).

## Predictions

<!-- predictions: generated by `python -m experiments.demos.predictions --write`; do not edit -->

τ = 0.08333 octaves per doubling (`verdicts.drift_tolerance` over log₂(2048/256) doublings).

### qk_norm: qk (A) → noqk (B)

- Engine rule diff, shared parameters: 0 differ (0 along width); only in A: 0, only in B: 0. Along width the shared rules are identical.
- Cross-variant (B at A's proxy constants): no engine prediction (a structural change, not a scaling axis: the engine leaves the O(1) base constants open); measured and reported.

### decay: gdn (A) → kda (B)

- Engine rule diff, shared parameters: 0 differ (0 along width); only in A: 4, only in B: 8. Along width the shared rules are identical.
- Cross-variant (B at A's proxy constants): no engine prediction (a structural change, not a scaling axis: the engine leaves the O(1) base constants open); measured and reported.

### granularity: moe1 (A) → moe4 (B)

The engine refuses moe1, moe4: no prediction (see the refusal below).

### Width transfer, per variant

| variant | stated | arm | axis | predicted optimum drift | slope interval | mismatched updates | engine factors (unread) |
|---|---|---|---|---|---|---|---|
| qk | 29 | Engine | width | fixed (within ±τ) | | | |
| qk | | SP | width | falls | [-1, 0] | `blocks.0.mixer.wk.weight` 1, `blocks.0.mixer.wo.weight` 1, `blocks.0.mixer.wq.weight` 1, `blocks.0.mixer.wv.weight` 1, `blocks.0.mlp.w1.weight` 1, `blocks.0.mlp.w2.weight` 1, `blocks.0.mlp.w3.weight` 1, `blocks.1.mixer.wk.weight` 1, `blocks.1.mixer.wo.weight` 1, `blocks.1.mixer.wq.weight` 1, `blocks.1.mixer.wv.weight` 1, `blocks.1.mlp.w1.weight` 1, `blocks.1.mlp.w2.weight` 1, `blocks.1.mlp.w3.weight` 1, `blocks.2.mixer.wk.weight` 1, `blocks.2.mixer.wo.weight` 1, `blocks.2.mixer.wq.weight` 1, `blocks.2.mixer.wv.weight` 1, `blocks.2.mlp.w1.weight` 1, `blocks.2.mlp.w2.weight` 1, `blocks.2.mlp.w3.weight` 1, `blocks.3.mixer.wk.weight` 1, `blocks.3.mixer.wo.weight` 1, `blocks.3.mixer.wq.weight` 1, `blocks.3.mixer.wv.weight` 1, `blocks.3.mlp.w1.weight` 1, `blocks.3.mlp.w2.weight` 1, `blocks.3.mlp.w3.weight` 1, `out.weight` 1 |  |
| qk | | μP | width | none | [0, 0] |  |  |
| noqk | 29 | Engine | width | fixed (within ±τ) | | | |
| noqk | | SP | width | falls | [-1, 0] | `blocks.0.mixer.wk.weight` 1, `blocks.0.mixer.wo.weight` 1, `blocks.0.mixer.wq.weight` 1, `blocks.0.mixer.wv.weight` 1, `blocks.0.mlp.w1.weight` 1, `blocks.0.mlp.w2.weight` 1, `blocks.0.mlp.w3.weight` 1, `blocks.1.mixer.wk.weight` 1, `blocks.1.mixer.wo.weight` 1, `blocks.1.mixer.wq.weight` 1, `blocks.1.mixer.wv.weight` 1, `blocks.1.mlp.w1.weight` 1, `blocks.1.mlp.w2.weight` 1, `blocks.1.mlp.w3.weight` 1, `blocks.2.mixer.wk.weight` 1, `blocks.2.mixer.wo.weight` 1, `blocks.2.mixer.wq.weight` 1, `blocks.2.mixer.wv.weight` 1, `blocks.2.mlp.w1.weight` 1, `blocks.2.mlp.w2.weight` 1, `blocks.2.mlp.w3.weight` 1, `blocks.3.mixer.wk.weight` 1, `blocks.3.mixer.wo.weight` 1, `blocks.3.mixer.wq.weight` 1, `blocks.3.mixer.wv.weight` 1, `blocks.3.mlp.w1.weight` 1, `blocks.3.mlp.w2.weight` 1, `blocks.3.mlp.w3.weight` 1, `out.weight` 1 |  |
| noqk | | μP | width | none | [0, 0] |  |  |
| gdn | 24 | Engine | width | fixed (within ±τ) | | | |
| gdn | | SP | width | falls | [-1, 0] | `blocks.0.mixer.a_proj.weight` 1, `blocks.0.mixer.b_proj.weight` 1, `blocks.0.mixer.g_proj.weight` 1, `blocks.0.mixer.wk.weight` 1, `blocks.0.mixer.wo.weight` 1, `blocks.0.mixer.wq.weight` 1, `blocks.0.mixer.wv.weight` 1, `blocks.0.mlp.w1.weight` 1, `blocks.0.mlp.w2.weight` 1, `blocks.0.mlp.w3.weight` 1, `blocks.1.mixer.a_proj.weight` 1, `blocks.1.mixer.b_proj.weight` 1, `blocks.1.mixer.g_proj.weight` 1, `blocks.1.mixer.wk.weight` 1, `blocks.1.mixer.wo.weight` 1, `blocks.1.mixer.wq.weight` 1, `blocks.1.mixer.wv.weight` 1, `blocks.1.mlp.w1.weight` 1, `blocks.1.mlp.w2.weight` 1, `blocks.1.mlp.w3.weight` 1, `blocks.2.mixer.a_proj.weight` 1, `blocks.2.mixer.b_proj.weight` 1, `blocks.2.mixer.g_proj.weight` 1, `blocks.2.mixer.wk.weight` 1, `blocks.2.mixer.wo.weight` 1, `blocks.2.mixer.wq.weight` 1, `blocks.2.mixer.wv.weight` 1, `blocks.2.mlp.w1.weight` 1, `blocks.2.mlp.w2.weight` 1, `blocks.2.mlp.w3.weight` 1, `blocks.3.mixer.a_proj.weight` 1, `blocks.3.mixer.b_proj.weight` 1, `blocks.3.mixer.g_proj.weight` 1, `blocks.3.mixer.wk.weight` 1, `blocks.3.mixer.wo.weight` 1, `blocks.3.mixer.wq.weight` 1, `blocks.3.mixer.wv.weight` 1, `blocks.3.mlp.w1.weight` 1, `blocks.3.mlp.w2.weight` 1, `blocks.3.mlp.w3.weight` 1, `out.weight` 1 |  |
| gdn | | μP | width | none | [0, 0] |  |  |
| kda | 27 | Engine | width | fixed (within ±τ) | | | |
| kda | | SP | width | falls | [-1, 0] | `blocks.0.mixer.b_proj.weight` 1, `blocks.0.mixer.f_down.weight` 1, `blocks.0.mixer.g_proj.weight` 1, `blocks.0.mixer.wk.weight` 1, `blocks.0.mixer.wo.weight` 1, `blocks.0.mixer.wq.weight` 1, `blocks.0.mixer.wv.weight` 1, `blocks.0.mlp.w1.weight` 1, `blocks.0.mlp.w2.weight` 1, `blocks.0.mlp.w3.weight` 1, `blocks.1.mixer.b_proj.weight` 1, `blocks.1.mixer.f_down.weight` 1, `blocks.1.mixer.g_proj.weight` 1, `blocks.1.mixer.wk.weight` 1, `blocks.1.mixer.wo.weight` 1, `blocks.1.mixer.wq.weight` 1, `blocks.1.mixer.wv.weight` 1, `blocks.1.mlp.w1.weight` 1, `blocks.1.mlp.w2.weight` 1, `blocks.1.mlp.w3.weight` 1, `blocks.2.mixer.b_proj.weight` 1, `blocks.2.mixer.f_down.weight` 1, `blocks.2.mixer.g_proj.weight` 1, `blocks.2.mixer.wk.weight` 1, `blocks.2.mixer.wo.weight` 1, `blocks.2.mixer.wq.weight` 1, `blocks.2.mixer.wv.weight` 1, `blocks.2.mlp.w1.weight` 1, `blocks.2.mlp.w2.weight` 1, `blocks.2.mlp.w3.weight` 1, `blocks.3.mixer.b_proj.weight` 1, `blocks.3.mixer.f_down.weight` 1, `blocks.3.mixer.g_proj.weight` 1, `blocks.3.mixer.wk.weight` 1, `blocks.3.mixer.wo.weight` 1, `blocks.3.mixer.wq.weight` 1, `blocks.3.mixer.wv.weight` 1, `blocks.3.mlp.w1.weight` 1, `blocks.3.mlp.w2.weight` 1, `blocks.3.mlp.w3.weight` 1, `out.weight` 1 |  |
| kda | | μP | width | none | [0, 0] |  |  |
| moe1 | refused: engine derivation issues: ['the built shares of the changes are not derived (a reduced scale of 41 monomials (more than 32)): read as the whole change built (the operator-norm bound)'] | | | | | | |
| moe4 | refused: engine derivation issues: ['the built shares of the changes are not derived (a reduced scale of 41 monomials (more than 32)): read as the whole change built (the operator-norm bound)'] | | | | | | |

<!-- /predictions -->

## Compute

`python -m experiments.demos.plan cost` prints the planned GPU-hours per variant and phase (`sweep.config_gpu_hours`'s
FLOP model at its assumed MFU, H100 bf16 peak 989 TF/s, 15% contingency) and their cost at $2 and $1.5 per GPU-hour,
before divergences. The
smoke phase measures the MFU (`plan mfu`); the delta mixers' chunked scan runs small matmuls in a Python loop over
tiles, so its MFU may fall well below the assumed one. Running it: `vast/README.md`.

## Change log

- 2026-11-12: registered.
- 2026-11-12, before any run: arm (d) across each pair registered, κ at init from `cross_arch.architecture_part`
  (task 134), on per-group optima of both variants; not run until its preconditions hold.
- 2026-11-13, before any run: depth fixed at 4 and untraced (the engine traces width and the ablation axis only);
  TOKENS 2²⁸ → 2²⁷; compared seeds 16 → 40 (Engine, SP), μP 3 and descriptive (the owner's budget); edge optima
  extended up to 3 times, then "beyond grid"; μP's proxy runs are SP's; X drops seed 1; the headline comparison
  added; refused variants have no runs; the predictions generated and frozen.
