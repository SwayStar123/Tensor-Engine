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
