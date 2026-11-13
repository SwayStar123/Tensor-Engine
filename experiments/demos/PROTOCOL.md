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
   and width-only μP do not. Does A's proxy base lr transfer zero-shot to B? Registered conditionally: at depth 4
   the engine refuses both variants today (task 132's monomial cap, "Predictions"), so the pair has no runs until it
   derives.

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
| D | arm (d) ("Arm (d)"), only for pairs its frozen export lets fire; relisted round by round within a launch (the sequential coordinate pass) |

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
- **Cross-variant optimum** (per pair and arm; today none runs: the granularity pair, the only one with a
  prediction, is refused at depth 4, "Predictions"): the same test on two points, A's and B's proxy curves, against the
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

Width drift (`--designs width`, 200 draws, seed 7, at 5420d7d; columns as the release's calibration table, the pass
rates at 16 / 40 compared seeds):

| law | seeds for 0.95 power [band] | fixed at +τ / −τ, max over n | falls at 0, max | se at 0.05 | drift-0 pass | beyond t | a compared divergence in the block |
|---|---|---|---|---|---|---|---|
| cubic | 38 [36, 44] | 0.000 / 0.000 | 0.000 | 0.0154 | 0.14 / 0.96 | 0.01 / 0.00 | 0.00 / 0.00 |
| quartic | 45 [43, 49] | 0.000 / 0.000 | 0.000 | 0.0154 | 0.04 / 0.90 | 0.00 / 0.00 | 0.00 / 0.00 |
| edge | 35 [34, 43] | 0.005 / 0.005 | 0.000 | 0.0154 | 0.17 / 0.96 | 0.00 / 0.01 | 0.00 / 0.00 |
| mnar | 38 [36, 44] | 0.000 / 0.000 | 0.000 | 0.0154 | 0.10 / 0.96 | 0.06 / 0.80 | 0.56 / 0.82 |
| diverge | 47 [42, 58] | 0.000 / 0.000 | 0.000 | 0.0154 | 0.07 / 0.88 | 0.01 / 0.70 | 0.78 / 0.82 |

At 40 seeds the Engine's power is 0.88–0.96 across the laws and the size under the null at most 0.005. The granularity
pair's cross-variant power (`--designs pair`) is conditional on its variants deriving; not regenerated at 5420d7d.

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

### qk_norm: qk (A) → noqk (B)

- Cannot fire: vacuous: the conversion moves a group by at most 0.0146 octaves; power 0.0553 < 0.95 at 3 seeds even at r = 0.05.
- Power at 3 seeds, r = 0.05: 0.0553.
- Runs 195 on qk, 331 on noqk: 8.0 GPU-h, wall-clock 1.5 h on 8 GPUs, before extensions.

| B group | A match | agreement | κ_A | κ_B | κ_A/κ_B | e_h/e_g | share | gates | moved (octaves) | U, or differences |
|---|---|---|---|---|---|---|---|---|---|---|
| `tok.weight` | tok.weight | exact key | 1929.26 | 1924.09 | 1.0027 | 1 | 1 |  | 0.003871 |  |
| `blocks.0.attn_norm.weight` | blocks.0.attn_norm.weight | exact key | 13.7346 | 13.6771 | 1.0042 | 1 | 1 | blocks.0.mixer.wk.weight, blocks.0.mixer.wq.weight | — | gated: blocks.0.mixer.wk.weight, blocks.0.mixer.wq.weight |
| `blocks.0.mixer.wq.weight` | blocks.0.mixer.wq.weight | exact key | 1409.29 | 1395.14 | 1.0101 | 1 | 1 |  | 0.01456 |  |
| `blocks.0.mixer.wk.weight` | blocks.0.mixer.wk.weight | exact key | 704.628 | 697.553 | 1.0101 | 1 | 1 |  | 0.01456 |  |
| `blocks.0.mixer.wv.weight` | blocks.0.mixer.wv.weight | exact key | 1448.33 | 1446.25 | 1.0014 | 1 | 1 | blocks.0.mixer.wk.weight, blocks.0.mixer.wq.weight | — | gated: blocks.0.mixer.wk.weight, blocks.0.mixer.wq.weight |
| `blocks.0.mixer.wo.weight` | blocks.0.mixer.wo.weight | exact key | 2213.36 | 2210.26 | 1.0014 | 1 | 1 |  | 0.002022 |  |
| `blocks.0.mlp_norm.weight` | blocks.0.mlp_norm.weight | exact key | 11.9221 | 11.9012 | 1.0018 | 1 | 1 | blocks.0.mlp.w1.weight, blocks.0.mlp.w3.weight | — | gated: blocks.0.mlp.w1.weight, blocks.0.mlp.w3.weight |
| `blocks.0.mlp.w1.weight` | blocks.0.mlp.w1.weight | exact key | 3629.98 | 3623.61 | 1.0018 | 1 | 1 | blocks.0.mlp.w3.weight | — | gated: blocks.0.mlp.w3.weight |
| `blocks.0.mlp.w3.weight` | blocks.0.mlp.w3.weight | exact key | 3525.11 | 3518.96 | 1.0017 | 1 | 1 | blocks.0.mlp.w1.weight | — | gated: blocks.0.mlp.w1.weight |
| `blocks.0.mlp.w2.weight` | blocks.0.mlp.w2.weight | exact key | 5845.73 | 5835.54 | 1.0017 | 1 | 1 |  | 0.002517 |  |
| `blocks.1.attn_norm.weight` | blocks.1.attn_norm.weight | exact key | 9.05527 | 9.02272 | 1.0036 | 1 | 1 | blocks.1.mixer.wk.weight, blocks.1.mixer.wq.weight | — | gated: blocks.1.mixer.wk.weight, blocks.1.mixer.wq.weight |
| `blocks.1.mixer.wq.weight` | blocks.1.mixer.wq.weight | exact key | 976.17 | 967.246 | 1.0092 | 1 | 1 |  | 0.01325 |  |
| `blocks.1.mixer.wk.weight` | blocks.1.mixer.wk.weight | exact key | 456.512 | 452.337 | 1.0092 | 1 | 1 |  | 0.01325 |  |
| `blocks.1.mixer.wv.weight` | blocks.1.mixer.wv.weight | exact key | 947.007 | 946.21 | 1.0008 | 1 | 1 | blocks.1.mixer.wk.weight, blocks.1.mixer.wq.weight | — | gated: blocks.1.mixer.wk.weight, blocks.1.mixer.wq.weight |
| `blocks.1.mixer.wo.weight` | blocks.1.mixer.wo.weight | exact key | 1655.43 | 1654.16 | 1.0008 | 1 | 1 |  | 0.001107 |  |
| `blocks.1.mlp_norm.weight` | blocks.1.mlp_norm.weight | exact key | 8.73393 | 8.72507 | 1.001 | 1 | 1 | blocks.1.mlp.w1.weight, blocks.1.mlp.w3.weight | — | gated: blocks.1.mlp.w1.weight, blocks.1.mlp.w3.weight |
| `blocks.1.mlp.w1.weight` | blocks.1.mlp.w1.weight | exact key | 2658.85 | 2656.14 | 1.001 | 1 | 1 | blocks.1.mlp.w3.weight | — | gated: blocks.1.mlp.w3.weight |
| `blocks.1.mlp.w3.weight` | blocks.1.mlp.w3.weight | exact key | 2582.88 | 2580.28 | 1.001 | 1 | 1 | blocks.1.mlp.w1.weight | — | gated: blocks.1.mlp.w1.weight |
| `blocks.1.mlp.w2.weight` | blocks.1.mlp.w2.weight | exact key | 4283.23 | 4278.91 | 1.001 | 1 | 1 |  | 0.001456 |  |
| `blocks.2.attn_norm.weight` | blocks.2.attn_norm.weight | exact key | 6.698 | 6.67696 | 1.0032 | 1 | 1 | blocks.2.mixer.wk.weight, blocks.2.mixer.wq.weight | — | gated: blocks.2.mixer.wk.weight, blocks.2.mixer.wq.weight |
| `blocks.2.mixer.wq.weight` | blocks.2.mixer.wq.weight | exact key | 749.307 | 742.953 | 1.0086 | 1 | 1 |  | 0.01229 |  |
| `blocks.2.mixer.wk.weight` | blocks.2.mixer.wk.weight | exact key | 333.739 | 330.908 | 1.0086 | 1 | 1 |  | 0.01229 |  |
| `blocks.2.mixer.wv.weight` | blocks.2.mixer.wv.weight | exact key | 695.193 | 694.934 | 1.0004 | 1 | 1 | blocks.2.mixer.wk.weight, blocks.2.mixer.wq.weight | — | gated: blocks.2.mixer.wk.weight, blocks.2.mixer.wq.weight |
| `blocks.2.mixer.wo.weight` | blocks.2.mixer.wo.weight | exact key | 1319.52 | 1319.09 | 1.0003 | 1 | 1 |  | 0.0004702 |  |
| `blocks.2.mlp_norm.weight` | blocks.2.mlp_norm.weight | exact key | 6.97756 | 6.97445 | 1.0004 | 1 | 1 | blocks.2.mlp.w1.weight, blocks.2.mlp.w3.weight | — | gated: blocks.2.mlp.w1.weight, blocks.2.mlp.w3.weight |
| `blocks.2.mlp.w1.weight` | blocks.2.mlp.w1.weight | exact key | 2125.43 | 2124.48 | 1.0004 | 1 | 1 | blocks.2.mlp.w3.weight | — | gated: blocks.2.mlp.w3.weight |
| `blocks.2.mlp.w3.weight` | blocks.2.mlp.w3.weight | exact key | 2062.16 | 2061.25 | 1.0004 | 1 | 1 | blocks.2.mlp.w1.weight | — | gated: blocks.2.mlp.w1.weight |
| `blocks.2.mlp.w2.weight` | blocks.2.mlp.w2.weight | exact key | 3419.71 | 3418.2 | 1.0004 | 1 | 1 |  | 0.0006372 |  |
| `blocks.3.attn_norm.weight` | blocks.3.attn_norm.weight | exact key | 5.28959 | 5.27474 | 1.0028 | 1 | 1 | blocks.3.mixer.wk.weight, blocks.3.mixer.wq.weight | — | gated: blocks.3.mixer.wk.weight, blocks.3.mixer.wq.weight |
| `blocks.3.mixer.wq.weight` | blocks.3.mixer.wq.weight | exact key | 610.557 | 605.692 | 1.008 | 1 | 1 |  | 0.01154 |  |
| `blocks.3.mixer.wk.weight` | blocks.3.mixer.wk.weight | exact key | 262.071 | 259.983 | 1.008 | 1 | 1 |  | 0.01154 |  |
| `blocks.3.mixer.wv.weight` | blocks.3.mixer.wv.weight | exact key | 544.559 | 544.559 | 1 | 1 | 1 | blocks.3.mixer.wk.weight, blocks.3.mixer.wq.weight | — | gated: blocks.3.mixer.wk.weight, blocks.3.mixer.wq.weight |
| `blocks.3.mixer.wo.weight` | blocks.3.mixer.wo.weight | exact key | 1089.11 | 1089.11 | 1 | 1 | 1 |  | 0 |  |
| `blocks.3.mlp_norm.weight` | blocks.3.mlp_norm.weight | exact key | 5.86934 | 5.86934 | 1 | 1 | 1 | blocks.3.mlp.w1.weight, blocks.3.mlp.w3.weight | — | gated: blocks.3.mlp.w1.weight, blocks.3.mlp.w3.weight |
| `blocks.3.mlp.w1.weight` | blocks.3.mlp.w1.weight | exact key | 1789.67 | 1789.67 | 1 | 1 | 1 | blocks.3.mlp.w3.weight | — | gated: blocks.3.mlp.w3.weight |
| `blocks.3.mlp.w3.weight` | blocks.3.mlp.w3.weight | exact key | 1732.76 | 1732.76 | 1 | 1 | 1 | blocks.3.mlp.w1.weight | — | gated: blocks.3.mlp.w1.weight |
| `blocks.3.mlp.w2.weight` | blocks.3.mlp.w2.weight | exact key | 2873.46 | 2873.46 | 1 | 1 | 1 |  | 0 |  |
| `norm.weight` | norm.weight | exact key | 12.7659 | 12.7659 | 1 | 1 | 1 |  | 0 |  |
| `out.weight` | out.weight | exact key | 27087.6 | 27087.6 | 1 | 1 | 1 |  | 0 |  |

- Stated: kappa at init, data law, independent tokens and targets, normalisation statistic at its mean, independent score rows, masked-row effects unconfirmed, first-step coherence ratios, first-step betas

### decay: gdn (A) → kda (B)

- Cannot fire: no group is converted (gated 60, κ undetermined 11; first-step constants refused: first-step coefficients of normalize: an L2 norm).
- Runs 335 on gdn, 587 on kda: 13.9 GPU-h, wall-clock 2.5 h on 8 GPUs, before extensions.

| B group | A match | agreement | κ_A | κ_B | κ_A/κ_B | e_h/e_g | share | gates | moved (octaves) | U, or differences |
|---|---|---|---|---|---|---|---|---|---|---|
| `tok.weight` | tok.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of normalize: an L2 norm |
| `blocks.0.attn_norm.weight` | blocks.0.attn_norm.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.0.mixer.b_proj.weight, blocks.0.mixer.decay_bias, blocks.0.mixer.g_proj.weight, blocks.0.mixer.k_conv, blocks.0.mixer.q_conv, blocks.0.mixer.v_conv | — | gated: blocks.0.mixer.b_proj.weight, blocks.0.mixer.decay_bias, blocks.0.mixer.g_proj.weight, blocks.0.mixer.k_conv, blocks.0.mixer.q_conv, blocks.0.mixer.v_conv |
| `blocks.0.mixer.wq.weight` | blocks.0.mixer.wq.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.0.mixer.g_proj.weight | — | gated: blocks.0.mixer.g_proj.weight |
| `blocks.0.mixer.q_conv` | blocks.0.mixer.q_conv | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.0.mixer.g_proj.weight | — | gated: blocks.0.mixer.g_proj.weight |
| `blocks.0.mixer.wk.weight` | blocks.0.mixer.wk.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.0.mixer.g_proj.weight | — | gated: blocks.0.mixer.g_proj.weight |
| `blocks.0.mixer.k_conv` | blocks.0.mixer.k_conv | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.0.mixer.g_proj.weight | — | gated: blocks.0.mixer.g_proj.weight |
| `blocks.0.mixer.wv.weight` | blocks.0.mixer.wv.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.0.mixer.g_proj.weight | — | gated: blocks.0.mixer.g_proj.weight |
| `blocks.0.mixer.v_conv` | blocks.0.mixer.v_conv | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.0.mixer.g_proj.weight | — | gated: blocks.0.mixer.g_proj.weight |
| `blocks.0.mixer.b_proj.weight` | blocks.0.mixer.b_proj.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.0.mixer.g_proj.weight | — | gated: blocks.0.mixer.g_proj.weight |
| `blocks.0.mixer.f_down.weight` | blocks.0.mixer.a_proj.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1/2 | blocks.0.mixer.g_proj.weight | — | gated: blocks.0.mixer.g_proj.weight |
| `blocks.0.mixer.f_up.weight` | blocks.0.mixer.a_proj.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1/2 | blocks.0.mixer.g_proj.weight | — | gated: blocks.0.mixer.g_proj.weight |
| `blocks.0.mixer.decay_bias` | blocks.0.mixer.decay_bias | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.0.mixer.g_proj.weight | — | gated: blocks.0.mixer.g_proj.weight |
| `blocks.0.mixer.g_proj.weight` | blocks.0.mixer.g_proj.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.0.mixer.b_proj.weight, blocks.0.mixer.decay_bias, blocks.0.mixer.k_conv, blocks.0.mixer.q_conv, blocks.0.mixer.v_conv | — | gated: blocks.0.mixer.b_proj.weight, blocks.0.mixer.decay_bias, blocks.0.mixer.k_conv, blocks.0.mixer.q_conv, blocks.0.mixer.v_conv |
| `blocks.0.mixer.wo.weight` | blocks.0.mixer.wo.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of normalize: an L2 norm |
| `blocks.0.mlp_norm.weight` | blocks.0.mlp_norm.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.0.mlp.w1.weight, blocks.0.mlp.w3.weight | — | gated: blocks.0.mlp.w1.weight, blocks.0.mlp.w3.weight |
| `blocks.0.mlp.w1.weight` | blocks.0.mlp.w1.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.0.mlp.w3.weight | — | gated: blocks.0.mlp.w3.weight |
| `blocks.0.mlp.w3.weight` | blocks.0.mlp.w3.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.0.mlp.w1.weight | — | gated: blocks.0.mlp.w1.weight |
| `blocks.0.mlp.w2.weight` | blocks.0.mlp.w2.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of normalize: an L2 norm |
| `blocks.1.attn_norm.weight` | blocks.1.attn_norm.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.1.mixer.b_proj.weight, blocks.1.mixer.decay_bias, blocks.1.mixer.g_proj.weight, blocks.1.mixer.k_conv, blocks.1.mixer.q_conv, blocks.1.mixer.v_conv | — | gated: blocks.1.mixer.b_proj.weight, blocks.1.mixer.decay_bias, blocks.1.mixer.g_proj.weight, blocks.1.mixer.k_conv, blocks.1.mixer.q_conv, blocks.1.mixer.v_conv |
| `blocks.1.mixer.wq.weight` | blocks.1.mixer.wq.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.1.mixer.g_proj.weight | — | gated: blocks.1.mixer.g_proj.weight |
| `blocks.1.mixer.q_conv` | blocks.1.mixer.q_conv | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.1.mixer.g_proj.weight | — | gated: blocks.1.mixer.g_proj.weight |
| `blocks.1.mixer.wk.weight` | blocks.1.mixer.wk.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.1.mixer.g_proj.weight | — | gated: blocks.1.mixer.g_proj.weight |
| `blocks.1.mixer.k_conv` | blocks.1.mixer.k_conv | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.1.mixer.g_proj.weight | — | gated: blocks.1.mixer.g_proj.weight |
| `blocks.1.mixer.wv.weight` | blocks.1.mixer.wv.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.1.mixer.g_proj.weight | — | gated: blocks.1.mixer.g_proj.weight |
| `blocks.1.mixer.v_conv` | blocks.1.mixer.v_conv | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.1.mixer.g_proj.weight | — | gated: blocks.1.mixer.g_proj.weight |
| `blocks.1.mixer.b_proj.weight` | blocks.1.mixer.b_proj.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.1.mixer.g_proj.weight | — | gated: blocks.1.mixer.g_proj.weight |
| `blocks.1.mixer.f_down.weight` | blocks.1.mixer.a_proj.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1/2 | blocks.1.mixer.g_proj.weight | — | gated: blocks.1.mixer.g_proj.weight |
| `blocks.1.mixer.f_up.weight` | blocks.1.mixer.a_proj.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1/2 | blocks.1.mixer.g_proj.weight | — | gated: blocks.1.mixer.g_proj.weight |
| `blocks.1.mixer.decay_bias` | blocks.1.mixer.decay_bias | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.1.mixer.g_proj.weight | — | gated: blocks.1.mixer.g_proj.weight |
| `blocks.1.mixer.g_proj.weight` | blocks.1.mixer.g_proj.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.1.mixer.b_proj.weight, blocks.1.mixer.decay_bias, blocks.1.mixer.k_conv, blocks.1.mixer.q_conv, blocks.1.mixer.v_conv | — | gated: blocks.1.mixer.b_proj.weight, blocks.1.mixer.decay_bias, blocks.1.mixer.k_conv, blocks.1.mixer.q_conv, blocks.1.mixer.v_conv |
| `blocks.1.mixer.wo.weight` | blocks.1.mixer.wo.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of normalize: an L2 norm |
| `blocks.1.mlp_norm.weight` | blocks.1.mlp_norm.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.1.mlp.w1.weight, blocks.1.mlp.w3.weight | — | gated: blocks.1.mlp.w1.weight, blocks.1.mlp.w3.weight |
| `blocks.1.mlp.w1.weight` | blocks.1.mlp.w1.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.1.mlp.w3.weight | — | gated: blocks.1.mlp.w3.weight |
| `blocks.1.mlp.w3.weight` | blocks.1.mlp.w3.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.1.mlp.w1.weight | — | gated: blocks.1.mlp.w1.weight |
| `blocks.1.mlp.w2.weight` | blocks.1.mlp.w2.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of normalize: an L2 norm |
| `blocks.2.attn_norm.weight` | blocks.2.attn_norm.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.2.mixer.b_proj.weight, blocks.2.mixer.decay_bias, blocks.2.mixer.g_proj.weight, blocks.2.mixer.k_conv, blocks.2.mixer.q_conv, blocks.2.mixer.v_conv | — | gated: blocks.2.mixer.b_proj.weight, blocks.2.mixer.decay_bias, blocks.2.mixer.g_proj.weight, blocks.2.mixer.k_conv, blocks.2.mixer.q_conv, blocks.2.mixer.v_conv |
| `blocks.2.mixer.wq.weight` | blocks.2.mixer.wq.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.2.mixer.g_proj.weight | — | gated: blocks.2.mixer.g_proj.weight |
| `blocks.2.mixer.q_conv` | blocks.2.mixer.q_conv | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.2.mixer.g_proj.weight | — | gated: blocks.2.mixer.g_proj.weight |
| `blocks.2.mixer.wk.weight` | blocks.2.mixer.wk.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.2.mixer.g_proj.weight | — | gated: blocks.2.mixer.g_proj.weight |
| `blocks.2.mixer.k_conv` | blocks.2.mixer.k_conv | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.2.mixer.g_proj.weight | — | gated: blocks.2.mixer.g_proj.weight |
| `blocks.2.mixer.wv.weight` | blocks.2.mixer.wv.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.2.mixer.g_proj.weight | — | gated: blocks.2.mixer.g_proj.weight |
| `blocks.2.mixer.v_conv` | blocks.2.mixer.v_conv | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.2.mixer.g_proj.weight | — | gated: blocks.2.mixer.g_proj.weight |
| `blocks.2.mixer.b_proj.weight` | blocks.2.mixer.b_proj.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.2.mixer.g_proj.weight | — | gated: blocks.2.mixer.g_proj.weight |
| `blocks.2.mixer.f_down.weight` | blocks.2.mixer.a_proj.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1/2 | blocks.2.mixer.g_proj.weight | — | gated: blocks.2.mixer.g_proj.weight |
| `blocks.2.mixer.f_up.weight` | blocks.2.mixer.a_proj.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1/2 | blocks.2.mixer.g_proj.weight | — | gated: blocks.2.mixer.g_proj.weight |
| `blocks.2.mixer.decay_bias` | blocks.2.mixer.decay_bias | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.2.mixer.g_proj.weight | — | gated: blocks.2.mixer.g_proj.weight |
| `blocks.2.mixer.g_proj.weight` | blocks.2.mixer.g_proj.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.2.mixer.b_proj.weight, blocks.2.mixer.decay_bias, blocks.2.mixer.k_conv, blocks.2.mixer.q_conv, blocks.2.mixer.v_conv | — | gated: blocks.2.mixer.b_proj.weight, blocks.2.mixer.decay_bias, blocks.2.mixer.k_conv, blocks.2.mixer.q_conv, blocks.2.mixer.v_conv |
| `blocks.2.mixer.wo.weight` | blocks.2.mixer.wo.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of normalize: an L2 norm |
| `blocks.2.mlp_norm.weight` | blocks.2.mlp_norm.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.2.mlp.w1.weight, blocks.2.mlp.w3.weight | — | gated: blocks.2.mlp.w1.weight, blocks.2.mlp.w3.weight |
| `blocks.2.mlp.w1.weight` | blocks.2.mlp.w1.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.2.mlp.w3.weight | — | gated: blocks.2.mlp.w3.weight |
| `blocks.2.mlp.w3.weight` | blocks.2.mlp.w3.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.2.mlp.w1.weight | — | gated: blocks.2.mlp.w1.weight |
| `blocks.2.mlp.w2.weight` | blocks.2.mlp.w2.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of normalize: an L2 norm |
| `blocks.3.attn_norm.weight` | blocks.3.attn_norm.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.3.mixer.b_proj.weight, blocks.3.mixer.decay_bias, blocks.3.mixer.g_proj.weight, blocks.3.mixer.k_conv, blocks.3.mixer.q_conv, blocks.3.mixer.v_conv | — | gated: blocks.3.mixer.b_proj.weight, blocks.3.mixer.decay_bias, blocks.3.mixer.g_proj.weight, blocks.3.mixer.k_conv, blocks.3.mixer.q_conv, blocks.3.mixer.v_conv |
| `blocks.3.mixer.wq.weight` | blocks.3.mixer.wq.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.3.mixer.g_proj.weight | — | gated: blocks.3.mixer.g_proj.weight |
| `blocks.3.mixer.q_conv` | blocks.3.mixer.q_conv | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.3.mixer.g_proj.weight | — | gated: blocks.3.mixer.g_proj.weight |
| `blocks.3.mixer.wk.weight` | blocks.3.mixer.wk.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.3.mixer.g_proj.weight | — | gated: blocks.3.mixer.g_proj.weight |
| `blocks.3.mixer.k_conv` | blocks.3.mixer.k_conv | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.3.mixer.g_proj.weight | — | gated: blocks.3.mixer.g_proj.weight |
| `blocks.3.mixer.wv.weight` | blocks.3.mixer.wv.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.3.mixer.g_proj.weight | — | gated: blocks.3.mixer.g_proj.weight |
| `blocks.3.mixer.v_conv` | blocks.3.mixer.v_conv | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.3.mixer.g_proj.weight | — | gated: blocks.3.mixer.g_proj.weight |
| `blocks.3.mixer.b_proj.weight` | blocks.3.mixer.b_proj.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.3.mixer.g_proj.weight | — | gated: blocks.3.mixer.g_proj.weight |
| `blocks.3.mixer.f_down.weight` | blocks.3.mixer.a_proj.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1/2 | blocks.3.mixer.g_proj.weight | — | gated: blocks.3.mixer.g_proj.weight |
| `blocks.3.mixer.f_up.weight` | blocks.3.mixer.a_proj.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1/2 | blocks.3.mixer.g_proj.weight | — | gated: blocks.3.mixer.g_proj.weight |
| `blocks.3.mixer.decay_bias` | blocks.3.mixer.decay_bias | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.3.mixer.g_proj.weight | — | gated: blocks.3.mixer.g_proj.weight |
| `blocks.3.mixer.g_proj.weight` | blocks.3.mixer.g_proj.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.3.mixer.b_proj.weight, blocks.3.mixer.decay_bias, blocks.3.mixer.k_conv, blocks.3.mixer.q_conv, blocks.3.mixer.v_conv | — | gated: blocks.3.mixer.b_proj.weight, blocks.3.mixer.decay_bias, blocks.3.mixer.k_conv, blocks.3.mixer.q_conv, blocks.3.mixer.v_conv |
| `blocks.3.mixer.wo.weight` | blocks.3.mixer.wo.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of normalize: an L2 norm |
| `blocks.3.mlp_norm.weight` | blocks.3.mlp_norm.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.3.mlp.w1.weight, blocks.3.mlp.w3.weight | — | gated: blocks.3.mlp.w1.weight, blocks.3.mlp.w3.weight |
| `blocks.3.mlp.w1.weight` | blocks.3.mlp.w1.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.3.mlp.w3.weight | — | gated: blocks.3.mlp.w3.weight |
| `blocks.3.mlp.w3.weight` | blocks.3.mlp.w3.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.3.mlp.w1.weight | — | gated: blocks.3.mlp.w1.weight |
| `blocks.3.mlp.w2.weight` | blocks.3.mlp.w2.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of normalize: an L2 norm |
| `norm.weight` | norm.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of normalize: an L2 norm |
| `out.weight` | out.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of normalize: an L2 norm |

- Stated: kappa at init, factorised rate split
- [1] first-step constants refused: first-step coefficients of normalize: an L2 norm

### granularity: moe1 (A) → moe4 (B)

- Cannot fire: moe1's engine arm refuses: engine derivation issues: ['the built shares of the changes are not derived (a reduced scale of 41 monomials (more than 32)): read as the whole change built (the operator-norm bound)']; moe4's engine arm refuses: engine derivation issues: ['the built shares of the changes are not derived (a reduced scale of 41 monomials (more than 32)): read as the whole change built (the operator-norm bound)']; no group is converted (gated 24, κ undetermined 19; first-step constants refused: first-step coefficients of blocks.0.mlp.w1: a transposed (tied), convolutional or grouped use).
- Runs 215 on moe1, 363 on moe4: 8.8 GPU-h, wall-clock 1.6 h on 8 GPUs, before extensions.

| B group | A match | agreement | κ_A | κ_B | κ_A/κ_B | e_h/e_g | share | gates | moved (octaves) | U, or differences |
|---|---|---|---|---|---|---|---|---|---|---|
| `tok.weight` | tok.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of blocks.0.mlp.w1: a transposed (tied), convolutional or grouped use |
| `blocks.0.attn_norm.weight` | blocks.0.attn_norm.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.0.mixer.wk.weight, blocks.0.mixer.wq.weight | — | gated: blocks.0.mixer.wk.weight, blocks.0.mixer.wq.weight |
| `blocks.0.mixer.wq.weight` | blocks.0.mixer.wq.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of blocks.0.mlp.w1: a transposed (tied), convolutional or grouped use |
| `blocks.0.mixer.wk.weight` | blocks.0.mixer.wk.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of blocks.0.mlp.w1: a transposed (tied), convolutional or grouped use |
| `blocks.0.mixer.wv.weight` | blocks.0.mixer.wv.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.0.mixer.wk.weight, blocks.0.mixer.wq.weight | — | gated: blocks.0.mixer.wk.weight, blocks.0.mixer.wq.weight |
| `blocks.0.mixer.wo.weight` | blocks.0.mixer.wo.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of blocks.0.mlp.w1: a transposed (tied), convolutional or grouped use |
| `blocks.0.mlp_norm.weight` | blocks.0.mlp_norm.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.0.mlp.router.weight, blocks.0.mlp.w1, blocks.0.mlp.w3 | — | gated: blocks.0.mlp.router.weight, blocks.0.mlp.w1, blocks.0.mlp.w3 |
| `blocks.0.mlp.router.weight` | blocks.0.mlp.router.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of blocks.0.mlp.w1: a transposed (tied), convolutional or grouped use |
| `blocks.0.mlp.w1` | blocks.0.mlp.w1 | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.0.mlp.router.weight, blocks.0.mlp.w3 | — | gated: blocks.0.mlp.router.weight, blocks.0.mlp.w3 |
| `blocks.0.mlp.w3` | blocks.0.mlp.w3 | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.0.mlp.router.weight, blocks.0.mlp.w1 | — | gated: blocks.0.mlp.router.weight, blocks.0.mlp.w1 |
| `blocks.0.mlp.w2` | blocks.0.mlp.w2 | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.0.mlp.router.weight | — | gated: blocks.0.mlp.router.weight |
| `blocks.1.attn_norm.weight` | blocks.1.attn_norm.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.1.mixer.wk.weight, blocks.1.mixer.wq.weight | — | gated: blocks.1.mixer.wk.weight, blocks.1.mixer.wq.weight |
| `blocks.1.mixer.wq.weight` | blocks.1.mixer.wq.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of blocks.0.mlp.w1: a transposed (tied), convolutional or grouped use |
| `blocks.1.mixer.wk.weight` | blocks.1.mixer.wk.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of blocks.0.mlp.w1: a transposed (tied), convolutional or grouped use |
| `blocks.1.mixer.wv.weight` | blocks.1.mixer.wv.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.1.mixer.wk.weight, blocks.1.mixer.wq.weight | — | gated: blocks.1.mixer.wk.weight, blocks.1.mixer.wq.weight |
| `blocks.1.mixer.wo.weight` | blocks.1.mixer.wo.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of blocks.0.mlp.w1: a transposed (tied), convolutional or grouped use |
| `blocks.1.mlp_norm.weight` | blocks.1.mlp_norm.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.1.mlp.router.weight, blocks.1.mlp.w1, blocks.1.mlp.w3 | — | gated: blocks.1.mlp.router.weight, blocks.1.mlp.w1, blocks.1.mlp.w3 |
| `blocks.1.mlp.router.weight` | blocks.1.mlp.router.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of blocks.0.mlp.w1: a transposed (tied), convolutional or grouped use |
| `blocks.1.mlp.w1` | blocks.1.mlp.w1 | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.1.mlp.router.weight, blocks.1.mlp.w3 | — | gated: blocks.1.mlp.router.weight, blocks.1.mlp.w3 |
| `blocks.1.mlp.w3` | blocks.1.mlp.w3 | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.1.mlp.router.weight, blocks.1.mlp.w1 | — | gated: blocks.1.mlp.router.weight, blocks.1.mlp.w1 |
| `blocks.1.mlp.w2` | blocks.1.mlp.w2 | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.1.mlp.router.weight | — | gated: blocks.1.mlp.router.weight |
| `blocks.2.attn_norm.weight` | blocks.2.attn_norm.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.2.mixer.wk.weight, blocks.2.mixer.wq.weight | — | gated: blocks.2.mixer.wk.weight, blocks.2.mixer.wq.weight |
| `blocks.2.mixer.wq.weight` | blocks.2.mixer.wq.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of blocks.0.mlp.w1: a transposed (tied), convolutional or grouped use |
| `blocks.2.mixer.wk.weight` | blocks.2.mixer.wk.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of blocks.0.mlp.w1: a transposed (tied), convolutional or grouped use |
| `blocks.2.mixer.wv.weight` | blocks.2.mixer.wv.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.2.mixer.wk.weight, blocks.2.mixer.wq.weight | — | gated: blocks.2.mixer.wk.weight, blocks.2.mixer.wq.weight |
| `blocks.2.mixer.wo.weight` | blocks.2.mixer.wo.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of blocks.0.mlp.w1: a transposed (tied), convolutional or grouped use |
| `blocks.2.mlp_norm.weight` | blocks.2.mlp_norm.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.2.mlp.router.weight, blocks.2.mlp.w1, blocks.2.mlp.w3 | — | gated: blocks.2.mlp.router.weight, blocks.2.mlp.w1, blocks.2.mlp.w3 |
| `blocks.2.mlp.router.weight` | blocks.2.mlp.router.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of blocks.0.mlp.w1: a transposed (tied), convolutional or grouped use |
| `blocks.2.mlp.w1` | blocks.2.mlp.w1 | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.2.mlp.router.weight, blocks.2.mlp.w3 | — | gated: blocks.2.mlp.router.weight, blocks.2.mlp.w3 |
| `blocks.2.mlp.w3` | blocks.2.mlp.w3 | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.2.mlp.router.weight, blocks.2.mlp.w1 | — | gated: blocks.2.mlp.router.weight, blocks.2.mlp.w1 |
| `blocks.2.mlp.w2` | blocks.2.mlp.w2 | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.2.mlp.router.weight | — | gated: blocks.2.mlp.router.weight |
| `blocks.3.attn_norm.weight` | blocks.3.attn_norm.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.3.mixer.wk.weight, blocks.3.mixer.wq.weight | — | gated: blocks.3.mixer.wk.weight, blocks.3.mixer.wq.weight |
| `blocks.3.mixer.wq.weight` | blocks.3.mixer.wq.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of blocks.0.mlp.w1: a transposed (tied), convolutional or grouped use |
| `blocks.3.mixer.wk.weight` | blocks.3.mixer.wk.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of blocks.0.mlp.w1: a transposed (tied), convolutional or grouped use |
| `blocks.3.mixer.wv.weight` | blocks.3.mixer.wv.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.3.mixer.wk.weight, blocks.3.mixer.wq.weight | — | gated: blocks.3.mixer.wk.weight, blocks.3.mixer.wq.weight |
| `blocks.3.mixer.wo.weight` | blocks.3.mixer.wo.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of blocks.0.mlp.w1: a transposed (tied), convolutional or grouped use |
| `blocks.3.mlp_norm.weight` | blocks.3.mlp_norm.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.3.mlp.router.weight, blocks.3.mlp.w1, blocks.3.mlp.w3 | — | gated: blocks.3.mlp.router.weight, blocks.3.mlp.w1, blocks.3.mlp.w3 |
| `blocks.3.mlp.router.weight` | blocks.3.mlp.router.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of blocks.0.mlp.w1: a transposed (tied), convolutional or grouped use |
| `blocks.3.mlp.w1` | blocks.3.mlp.w1 | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.3.mlp.router.weight, blocks.3.mlp.w3 | — | gated: blocks.3.mlp.router.weight, blocks.3.mlp.w3 |
| `blocks.3.mlp.w3` | blocks.3.mlp.w3 | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.3.mlp.router.weight, blocks.3.mlp.w1 | — | gated: blocks.3.mlp.router.weight, blocks.3.mlp.w1 |
| `blocks.3.mlp.w2` | blocks.3.mlp.w2 | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 | blocks.3.mlp.router.weight | — | gated: blocks.3.mlp.router.weight |
| `norm.weight` | norm.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of blocks.0.mlp.w1: a transposed (tied), convolutional or grouped use |
| `out.weight` | out.weight | exact key | undetermined [1] | undetermined [1] | — | 1 | 1 |  | — | κ undetermined: first-step constants refused: first-step coefficients of blocks.0.mlp.w1: a transposed (tied), convolutional or grouped use |

- Stated: kappa at init
- [1] first-step constants refused: first-step coefficients of blocks.0.mlp.w1: a transposed (tied), convolutional or grouped use

<!-- /arm (d) inputs -->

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
- 2026-11-13, before any run: arm (d)'s inputs frozen (`arm_d_inputs.json`, generated block), its conversion and
  verdict committed (`arm_d.py`), a per-group lr in the runner (`RunConfig.group_lr`) and phase D; no registered pair can
  fire (qk_norm vacuous, decay unconverted, granularity pending task 132's depth-4 derivation and #235's route step).
